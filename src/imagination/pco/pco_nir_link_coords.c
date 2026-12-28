/*
 * Copyright © 2026 Mesa contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_link_coords.c
 *
 * \brief Moves the calculation of texture coordinates to the vertex shader.
 *
 * Filters sample a texture several times at an interpolated coordinate plus a
 * per-draw offset. Interpolation is free, so interpolate the coordinate of each
 * sample instead of calculating it for each pixel.
 *
 * The results can differ in the last bit, because interpolating a sum rounds
 * differently than adding to an interpolated value. Vulkan allows that unless
 * the shader asks for exact results, and those are left alone.
 *
 * Every varying costs vertex and parameter memory. That is only worth it for a
 * few big triangles, so this is limited to vertex shaders that write a constant
 * W: those draw screen aligned rectangles, not 3D meshes.
 */

#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_internal.h"
#include "util/hash_table.h"
#include "util/macros.h"

#include <stdbool.h>
#include <stdint.h>

/** Components that can be passed between the stages. */
#define MAX_COMPS 64

struct link_state {
   nir_shader *producer;
   nir_shader *consumer;

   /** Vertex shader values of each component of the outputs. */
   nir_scalar outputs[32][4];
   uint32_t used_slots;

   nir_builder vs;
   struct hash_table *remap;
};

/** Whether the value is the same for the whole draw and can be recalculated. */
static bool is_draw_const(nir_def *def, unsigned depth)
{
   nir_instr *instr = nir_def_instr(def);

   if (depth > 8)
      return false;

   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      switch (alu->op) {
      case nir_op_mov:
      case nir_op_fneg:
      case nir_op_fadd:
      case nir_op_fmul:
      case nir_op_ffma:
         break;

      default:
         return false;
      }

      if (alu->def.bit_size != 32)
         return false;

      for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s) {
         if (!is_draw_const(alu->src[s].src.ssa, depth + 1))
            return false;
      }

      return true;
   }

   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);

      if (!nir_deref_mode_is(deref, nir_var_mem_ubo))
         return false;

      switch (deref->deref_type) {
      case nir_deref_type_cast:
      case nir_deref_type_struct:
         return is_draw_const(deref->parent.ssa, depth + 1);

      case nir_deref_type_array:
         return nir_src_is_const(deref->arr.index) &&
                is_draw_const(deref->parent.ssa, depth + 1);

      default:
         return false;
      }
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      switch (intr->intrinsic) {
      case nir_intrinsic_vulkan_resource_index:
         return nir_intrinsic_desc_type(intr) ==
                   nir_descriptor_type_uniform_buffer &&
                nir_src_is_const(intr->src[0]);

      case nir_intrinsic_load_vulkan_descriptor:
         return is_draw_const(intr->src[0].ssa, depth + 1);

      case nir_intrinsic_load_deref:
         return is_draw_const(intr->src[0].ssa, depth + 1);

      default:
         return false;
      }
   }

   default:
      return false;
   }
}

/** Returns the interpolated input that a scalar is, or NULL. */
static nir_variable *get_input(nir_scalar scalar, unsigned *comp)
{
   if (!nir_scalar_is_intrinsic(scalar) ||
       nir_scalar_intrinsic_op(scalar) != nir_intrinsic_load_deref)
      return NULL;

   nir_deref_instr *deref =
      nir_src_as_deref(nir_def_as_intrinsic(scalar.def)->src[0]);
   if (deref->deref_type != nir_deref_type_var ||
       !nir_deref_mode_is(deref, nir_var_shader_in))
      return NULL;

   nir_variable *var = deref->var;
   if (var->data.location < VARYING_SLOT_VAR0 ||
       var->data.location > VARYING_SLOT_VAR31 || var->data.centroid ||
       var->data.sample || var->data.per_primitive || var->data.per_vertex ||
       (var->data.interpolation != INTERP_MODE_NONE &&
        var->data.interpolation != INTERP_MODE_SMOOTH) ||
       !glsl_type_is_vector_or_scalar(var->type) ||
       glsl_get_base_type(var->type) != GLSL_TYPE_FLOAT)
      return NULL;

   *comp = var->data.location_frac + scalar.comp;
   return var;
}

/**
 * Whether interpolating the result of an expression gives the same as
 * calculating it with interpolated inputs.
 *
 * \param[out] calculated Whether there is anything to calculate.
 */
static bool is_linear(struct link_state *state,
                      nir_scalar scalar,
                      bool *calculated,
                      unsigned depth)
{
   unsigned comp;
   nir_variable *var = get_input(scalar, &comp);

   if (var) {
      return state->outputs[var->data.location - VARYING_SLOT_VAR0][comp].def !=
             NULL;
   }

   if (depth > 8 || !nir_scalar_is_alu(scalar))
      return false;

   nir_alu_instr *alu = nir_def_as_alu(scalar.def);
   if (alu->def.bit_size != 32 || nir_alu_instr_is_exact(alu) ||
       (alu->fp_math_ctrl & nir_fp_preserve_inf))
      return false;

   nir_scalar src[3];
   bool is_const[3] = { false, false, false };
   for (unsigned s = 0; s < MIN2(nir_op_infos[alu->op].num_inputs, 3); ++s) {
      if (nir_op_infos[alu->op].input_sizes[s] != 0 &&
          !nir_op_is_vec(alu->op))
         return false;
      src[s] = nir_scalar_chase_alu_src(scalar, s);
      is_const[s] = is_draw_const(src[s].def, 0);
   }

   switch (alu->op) {
   case nir_op_mov:
      return is_linear(state, src[0], calculated, depth + 1);

   case nir_op_fneg:
      *calculated = true;
      return is_linear(state, src[0], calculated, depth + 1);

   case nir_op_fadd:
   case nir_op_fmul:
      *calculated = true;
      if (is_const[0] == is_const[1])
         return false;
      return is_linear(state, src[is_const[0]], calculated, depth + 1);

   case nir_op_ffma:
      *calculated = true;
      if (is_const[0] && is_const[1])
         return !is_const[2] && is_linear(state, src[2], calculated, depth + 1);
      return is_const[2] && is_const[0] != is_const[1] &&
             is_linear(state, src[is_const[0]], calculated, depth + 1);

   default:
      return false;
   }
}

static nir_def *clone_const(struct link_state *state, nir_def *def)
{
   struct hash_entry *entry = _mesa_hash_table_search(state->remap, def);
   if (entry)
      return entry->data;

   nir_instr *instr = nir_def_instr(def);

   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s)
         clone_const(state, alu->src[s].src.ssa);
      break;
   }

   case nir_instr_type_deref: {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      clone_const(state, deref->parent.ssa);
      if (deref->deref_type == nir_deref_type_array)
         clone_const(state, deref->arr.index.ssa);
      break;
   }

   case nir_instr_type_intrinsic:
      clone_const(state, nir_instr_as_intrinsic(instr)->src[0].ssa);
      break;

   default:
      break;
   }

   nir_instr *clone =
      nir_instr_clone_deep(state->producer, instr, state->remap);
   nir_builder_instr_insert(&state->vs, clone);

   return nir_instr_def(clone);
}

/** Calculates a linear expression in the vertex shader. */
static nir_def *clone_linear(struct link_state *state, nir_scalar scalar)
{
   nir_builder *b = &state->vs;
   unsigned comp;
   nir_variable *var = get_input(scalar, &comp);

   if (var) {
      nir_scalar out =
         state->outputs[var->data.location - VARYING_SLOT_VAR0][comp];
      return nir_channel(b, out.def, out.comp);
   }

   if (is_draw_const(scalar.def, 0))
      return nir_channel(b, clone_const(state, scalar.def), scalar.comp);

   nir_alu_instr *alu = nir_def_as_alu(scalar.def);
   nir_def *src[3];
   for (unsigned s = 0; s < nir_op_infos[alu->op].num_inputs; ++s)
      src[s] = clone_linear(state, nir_scalar_chase_alu_src(scalar, s));

   switch (alu->op) {
   case nir_op_mov:
      return src[0];
   case nir_op_fneg:
      return nir_fneg(b, src[0]);
   case nir_op_fadd:
      return nir_fadd(b, src[0], src[1]);
   case nir_op_fmul:
      return nir_fmul(b, src[0], src[1]);
   case nir_op_ffma:
      return nir_ffma(b, src[0], src[1], src[2]);
   default:
      UNREACHABLE("");
   }
}

/** Finds the values of all outputs. Returns false if W is not constant. */
static bool gather_outputs(struct link_state *state)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(state->producer);
   bool const_w = false;

   if (impl->num_blocks == 0 ||
       nir_start_block(impl) != nir_impl_last_block(impl))
      return false;

   nir_foreach_instr (instr, nir_start_block(impl)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_deref)
         continue;

      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (!nir_deref_mode_is(deref, nir_var_shader_out))
         continue;

      nir_variable *var = nir_deref_instr_get_variable(deref);
      if (deref->deref_type != nir_deref_type_var) {
         /* An array, only a problem if it's the position. */
         if (!var || var->data.location == VARYING_SLOT_POS)
            return false;
         continue;
      }

      u_foreach_bit (c, nir_intrinsic_write_mask(intr)) {
         nir_scalar value = nir_scalar_resolved(intr->src[1].ssa, c);

         if (var->data.location == VARYING_SLOT_POS) {
            if (c == 3) {
               const_w = nir_scalar_is_const(value) &&
                         nir_scalar_as_float(value) == 1.0;
            }
         } else if (var->data.location >= VARYING_SLOT_VAR0 &&
                    var->data.location <= VARYING_SLOT_VAR31 &&
                    glsl_type_is_vector_or_scalar(var->type) &&
                    value.def->bit_size == 32) {
            state->outputs[var->data.location - VARYING_SLOT_VAR0]
                          [var->data.location_frac + c] = value;
         }
      }
   }

   return const_w;
}

static void gather_slots(struct link_state *state, nir_shader *nir, bool out)
{
   nir_foreach_variable_with_modes (var,
                                    nir,
                                    out ? nir_var_shader_out
                                        : nir_var_shader_in) {
      if (var->data.location < VARYING_SLOT_VAR0 ||
          var->data.location > VARYING_SLOT_VAR31)
         continue;

      unsigned slots = glsl_count_attribute_slots(var->type, false);
      state->used_slots |=
         BITFIELD_RANGE(var->data.location - VARYING_SLOT_VAR0,
                        MIN2(slots,
                             32 - (var->data.location - VARYING_SLOT_VAR0)));
   }
}

static nir_variable *
create_varying(nir_shader *nir, nir_variable_mode mode, unsigned slot)
{
   nir_variable *var =
      nir_variable_create(nir, mode, glsl_vec2_type(), "linked_coord");
   var->data.location = VARYING_SLOT_VAR0 + slot;
   var->data.interpolation = INTERP_MODE_SMOOTH;
   return var;
}

/** Gets the coordinates of a sample if they can be interpolated. */
static bool get_coords(struct link_state *state,
                       nir_tex_instr *tex,
                       nir_scalar xy[2],
                       bool *calculated)
{
   int src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (src < 0 || tex->sampler_dim != GLSL_SAMPLER_DIM_2D ||
       tex->coord_components != 2 || tex->is_array ||
       nir_tex_instr_src_type(tex, src) != nir_type_float ||
       tex->src[src].src.ssa->bit_size != 32)
      return false;

   for (unsigned c = 0; c < 2; ++c) {
      xy[c] = nir_scalar_resolved(tex->src[src].src.ssa, c);
      if (!is_linear(state, xy[c], calculated, 0))
         return false;
   }

   return true;
}

/**
 * \brief Moves the calculation of texture coordinates to the vertex shader.
 *
 * \param[in,out] producer Vertex shader.
 * \param[in,out] consumer Fragment shader.
 * \return True if anything was moved.
 */
bool pco_nir_link_coords(nir_shader *producer, nir_shader *consumer)
{
   if (producer->info.stage != MESA_SHADER_VERTEX ||
       consumer->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   struct link_state state = {
      .producer = producer,
      .consumer = consumer,
   };

   if (!gather_outputs(&state))
      return false;

   gather_slots(&state, producer, true);
   gather_slots(&state, consumer, false);

   nir_function_impl *vs_impl = nir_shader_get_entrypoint(producer);
   nir_function_impl *fs_impl = nir_shader_get_entrypoint(consumer);
   state.vs = nir_builder_at(nir_after_impl(vs_impl));
   state.remap = _mesa_pointer_hash_table_create(NULL);

   unsigned comps = util_bitcount(state.used_slots) * 4;
   bool any = false;

   nir_foreach_block (block, fs_impl) {
      nir_foreach_instr (instr, block) {
         nir_scalar xy[2];
         bool calculated = false;
         any |= instr->type == nir_instr_type_tex &&
                get_coords(&state, nir_instr_as_tex(instr), xy, &calculated) &&
                calculated;
      }
   }

   /* Pass on those that don't need any calculation as well, so that all of them
    * are next to each other and can be interpolated together.
    */
   nir_foreach_block (block, fs_impl) {
      nir_foreach_instr_safe (instr, block) {
         nir_scalar xy[2];
         bool calculated = false;
         if (!any || instr->type != nir_instr_type_tex ||
             !get_coords(&state, nir_instr_as_tex(instr), xy, &calculated))
            continue;

         if (comps + 2 > MAX_COMPS || state.used_slots == ~0U)
            break;

         unsigned slot = ffs(~state.used_slots) - 1;
         state.used_slots |= BITFIELD_BIT(slot);
         comps += 2;

         nir_def *value = nir_vec2(&state.vs,
                                   clone_linear(&state, xy[0]),
                                   clone_linear(&state, xy[1]));
         nir_store_var(&state.vs,
                       create_varying(producer, nir_var_shader_out, slot),
                       value,
                       0x3);

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         nir_builder b = nir_builder_at(nir_before_instr(instr));
         nir_def *in =
            nir_load_var(&b, create_varying(consumer, nir_var_shader_in, slot));
         int src = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         nir_src_rewrite(&tex->src[src].src, in);
      }
   }

   _mesa_hash_table_destroy(state.remap, NULL);

   nir_progress(any, vs_impl, nir_metadata_control_flow);
   nir_progress(any, fs_impl, nir_metadata_control_flow);

   return any;
}
