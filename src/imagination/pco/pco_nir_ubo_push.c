/*
 * Copyright © 2026 Mesa contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_ubo_push.c
 *
 * \brief PCO NIR pass to load uniform buffer data into shareds.
 *
 * Loads of constant uniform buffer ranges are replaced with reads of shared
 * registers, which the driver fills once per draw instead of the shader loading
 * the data for every instance.
 */

#include "nir.h"
#include "nir_builder.h"
#include "pco.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>
#include <stdlib.h>

/** Largest gap between two loads that is still loaded as one range. */
#define MAX_GAP_DWORDS 4

struct ubo_load {
   nir_intrinsic_instr *intr;
   unsigned desc_set;
   unsigned binding;
   unsigned offset; /* dwords */
   unsigned count; /* dwords */
};

static bool get_ubo_load(nir_intrinsic_instr *intr,
                         const pco_common_data *common,
                         struct ubo_load *load)
{
   if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size != 32 ||
       !nir_src_is_const(intr->src[1])) {
      return false;
   }

   nir_scalar packed_desc = nir_scalar_resolved(intr->src[0].ssa, 0);
   nir_scalar elem = nir_scalar_resolved(intr->src[0].ssa, 1);
   if (!nir_scalar_is_const(packed_desc) || !nir_scalar_is_const(elem) ||
       nir_scalar_as_uint(elem) != 0) {
      return false;
   }

   unsigned desc_set;
   unsigned binding;
   pco_unpack_desc(nir_scalar_as_uint(packed_desc), &desc_set, &binding);

   const pco_descriptor_set_data *set_data = &common->desc_sets[desc_set];
   if (!set_data->bindings || binding >= set_data->binding_count ||
       !set_data->bindings[binding].can_push_ubo) {
      return false;
   }

   unsigned offset = nir_src_as_uint(intr->src[1]);
   if (offset % 4)
      return false;

   *load = (struct ubo_load){
      .intr = intr,
      .desc_set = desc_set,
      .binding = binding,
      .offset = offset / 4,
      .count = intr->def.num_components,
   };

   return true;
}

static int cmp_loads(const void *lhs, const void *rhs)
{
   const struct ubo_load *l = lhs;
   const struct ubo_load *r = rhs;

   if (l->desc_set != r->desc_set)
      return l->desc_set < r->desc_set ? -1 : 1;

   if (l->binding != r->binding)
      return l->binding < r->binding ? -1 : 1;

   if (l->offset != r->offset)
      return l->offset < r->offset ? -1 : 1;

   return 0;
}

/** Finds or makes a range for the load; loads have to be sorted. */
static pco_ubo_push_range *add_load(pco_ubo_push_data *push,
                                    const struct ubo_load *load)
{
   if (push->range_count > 0) {
      pco_ubo_push_range *last = &push->ranges[push->range_count - 1];
      unsigned end = last->offset + last->count;

      if (last->desc_set == load->desc_set && last->binding == load->binding &&
          load->offset <= end + MAX_GAP_DWORDS) {
         unsigned new_end = MAX2(end, load->offset + load->count);

         if (push->range.count + new_end - end <= PCO_MAX_UBO_PUSH_DWORDS) {
            push->range.count += new_end - end;
            last->count += new_end - end;
            return last;
         }
      }
   }

   if (push->range_count == PCO_MAX_UBO_PUSH_RANGES ||
       push->range.count + load->count > PCO_MAX_UBO_PUSH_DWORDS) {
      return NULL;
   }

   pco_ubo_push_range *range = &push->ranges[push->range_count++];
   *range = (pco_ubo_push_range){
      .desc_set = load->desc_set,
      .binding = load->binding,
      .offset = load->offset,
      .count = load->count,
      .start = push->range.count,
   };

   push->range.count += load->count;

   return range;
}

/**
 * \brief Replaces constant uniform buffer loads with shared register reads.
 *
 * \param[in,out] shader NIR shader.
 * \param[in,out] common Shader common data.
 * \return True if the pass made progress.
 */
bool pco_nir_push_ubos(nir_shader *shader, pco_common_data *common)
{
   pco_ubo_push_data *push = &common->ubo_push;
   nir_function_impl *impl = nir_shader_get_entrypoint(shader);
   bool progress = false;

   assert(!push->range_count);

   if (PCO_DEBUG(NO_UBO_PUSH))
      return nir_no_progress(impl);

   struct util_dynarray loads;
   util_dynarray_init(&loads, NULL);

   nir_foreach_block (block, impl) {
      nir_foreach_instr (instr, block) {
         struct ubo_load load;
         if (instr->type == nir_instr_type_intrinsic &&
             get_ubo_load(nir_instr_as_intrinsic(instr), common, &load)) {
            util_dynarray_append(&loads, load);
         }
      }
   }

   if (loads.size > 0) {
      qsort(loads.data,
            util_dynarray_num_elements(&loads, struct ubo_load),
            sizeof(struct ubo_load),
            cmp_loads);
   }

   nir_builder b = nir_builder_create(impl);
   util_dynarray_foreach (&loads, struct ubo_load, load) {
      const pco_ubo_push_range *range = add_load(push, load);
      if (!range)
         continue;

      b.cursor = nir_before_instr(&load->intr->instr);

      nir_def *chans[NIR_MAX_VEC_COMPONENTS];
      for (unsigned c = 0; c < load->count; ++c) {
         chans[c] =
            nir_load_preamble(&b,
                              1,
                              32,
                              .base = range->start + load->offset -
                                      range->offset + c);
      }

      nir_def_replace(&load->intr->def, nir_vec(&b, chans, load->count));
      progress = true;
   }

   util_dynarray_fini(&loads);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}
