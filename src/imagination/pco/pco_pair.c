/*
 * Copyright © 2026 Mesa contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_pair.c
 *
 * \brief PCO ALU instruction pairing.
 *
 * A main instruction group can issue two float MADs, one in phase 0
 * (S0..S2 -> W0) and one in phase 1 (S3..S5 -> W1). Pair independent scalar
 * fadd/fmul/fmad instructions of a block so that they share a group.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/ralloc.h"

#include <stdbool.h>
#include <stdint.h>

/** How many instructions to look ahead for a partner. */
#define PAIR_WINDOW 32

/** Defining/using position of SSA variables within the current block. */
struct pair_def {
   unsigned block; /** Block index + 1. */
   unsigned pos; /** Position in the block. */
};

struct mad_srcs {
   pco_ref src[3];
   bool sat;
   bool pos; /** max(result, 0), only possible in phase 0. */
};

static inline bool is_plain_alu(pco_instr *instr)
{
   if (instr->op != PCO_OP_FADD && instr->op != PCO_OP_FMUL &&
       instr->op != PCO_OP_FMAD && instr->op != PCO_OP_FMAD_POS) {
      return false;
   }

   return pco_instr_get_rpt(instr) <= 1 &&
          pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX &&
          !pco_instr_get_olchk(instr) && !pco_instr_get_end(instr) &&
          !pco_instr_get_atom(instr);
}

/** Registers that don't change while a shader runs. Vertex inputs can only be
 * reused for something else by register allocation, which comes later.
 */
static inline bool is_ro_reg(pco_ref ref)
{
   if (!pco_ref_is_reg(ref))
      return false;

   enum pco_reg_class reg_class = pco_ref_get_reg_class(ref);
   return reg_class == PCO_REG_CLASS_CONST ||
          reg_class == PCO_REG_CLASS_SHARED || reg_class == PCO_REG_CLASS_VTXIN;
}

static bool can_pair(pco_instr *instr)
{
   if (!is_plain_alu(instr))
      return false;

   if (instr->op == PCO_OP_FMAD && pco_instr_get_lp(instr))
      return false;

   if (!pco_ref_is_ssa(instr->dest[0]) || !pco_ref_is_scalar(instr->dest[0]))
      return false;

   pco_foreach_instr_src (psrc, instr) {
      if (!pco_ref_is_scalar(*psrc))
         return false;

      if (!pco_ref_is_ssa(*psrc) && !is_ro_reg(*psrc))
         return false;
   }

   return true;
}

/** Expresses an instruction as an (exactly equivalent) fmad. */
static bool to_mad(pco_instr *instr, struct mad_srcs *mad)
{
   mad->pos = instr->op == PCO_OP_FMAD_POS;
   mad->sat = !mad->pos && pco_instr_get_sat(instr);

   switch (instr->op) {
   case PCO_OP_FMAD:
   case PCO_OP_FMAD_POS:
      for (unsigned s = 0; s < 3; ++s)
         mad->src[s] = instr->src[s];
      return true;

   case PCO_OP_FMUL:
      if (instr->src[0].flr)
         return false;

      /* a * b + -0.0 */
      mad->src[0] = instr->src[0];
      mad->src[1] = instr->src[1];
      mad->src[2] = pco_nzero;
      return true;

   case PCO_OP_FADD:
      /* b * 1.0 + a; only the addend supports floor. */
      mad->src[0] = instr->src[1];
      mad->src[1] = pco_fone;
      mad->src[2] = instr->src[0];
      return true;

   default:
      return false;
   }
}

static bool mad_fits(struct mad_srcs *mad, unsigned phase)
{
   for (unsigned s = 0; s < 3; ++s) {
      if (!ref_src_map_valid(mad->src[s], PCO_IO_S0 + phase * 3 + s, NULL))
         return false;
   }

   return true;
}

/** Tries to make a mad fit a phase by swapping commutative sources. */
static bool legalize_mad(pco_instr *instr, struct mad_srcs *mad, unsigned phase)
{
   if (mad_fits(mad, phase))
      return true;

   SWAP(mad->src[0], mad->src[1]);
   if (mad_fits(mad, phase))
      return true;
   SWAP(mad->src[0], mad->src[1]);

   /* a + b: swap the addends. */
   if (instr->op == PCO_OP_FADD && !mad->src[2].flr) {
      SWAP(mad->src[0], mad->src[2]);
      if (mad_fits(mad, phase))
         return true;
      SWAP(mad->src[0], mad->src[2]);
   }

   return false;
}

static bool reads_ssa(pco_instr *instr, unsigned val)
{
   pco_foreach_instr_src_ssa (psrc, instr) {
      if (psrc->val == val)
         return true;
   }

   return false;
}

/** Whether instr's sources are all available before position pos. */
static bool srcs_ready(pco_instr *instr,
                       const struct pair_def *defs,
                       unsigned block,
                       unsigned pos)
{
   pco_foreach_instr_src_ssa (psrc, instr) {
      const struct pair_def *def = &defs[psrc->val];
      if (def->block == block && def->pos >= pos)
         return false;
   }

   return true;
}

static bool is_barrier(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_CNDST:
   case PCO_OP_CNDEF:
   case PCO_OP_CNDSM:
   case PCO_OP_CNDLT:
   case PCO_OP_CNDEND:
   case PCO_OP_BR:
   case PCO_OP_BR_NEXT:
   case PCO_OP_BR_SKIP_NEXT:
   case PCO_OP_BREAK:
   case PCO_OP_CONTINUE:
   case PCO_OP_MUTEX:
   case PCO_OP_FENCE:
   case PCO_OP_NOP:
      return true;

   default:
      return false;
   }
}

static pco_instr *
emit_pair(pco_func *func, pco_instr *at, pco_instr *a, pco_instr *b)
{
   struct mad_srcs ma, mb;
   if (!to_mad(a, &ma) || !to_mad(b, &mb))
      return NULL;

   if (ma.pos && mb.pos)
      return NULL;

   if (mb.pos || !legalize_mad(a, &ma, 0) || !legalize_mad(b, &mb, 1)) {
      if (ma.pos || !legalize_mad(b, &mb, 0) || !legalize_mad(a, &ma, 1))
         return NULL;

      SWAP(a, b);
      SWAP(ma, mb);
   }

   pco_builder bld = pco_builder_create(func, pco_cursor_before_instr(at));
   if (ma.pos) {
      return pco_fmad2_pos(&bld,
                           a->dest[0],
                           b->dest[0],
                           ma.src[0],
                           ma.src[1],
                           ma.src[2],
                           mb.src[0],
                           mb.src[1],
                           mb.src[2],
                           .sat1 = mb.sat);
   }

   return pco_fmad2(&bld,
                    a->dest[0],
                    b->dest[0],
                    ma.src[0],
                    ma.src[1],
                    ma.src[2],
                    mb.src[0],
                    mb.src[1],
                    mb.src[2],
                    .sat = ma.sat,
                    .sat1 = mb.sat);
}

static bool pair_block(pco_func *func, pco_block *block, struct pair_def *defs)
{
   bool progress = false;
   unsigned block_id = block->index + 1;
   unsigned count = 0;

   pco_foreach_instr_in_block (instr, block) {
      ++count;
   }

   if (count < 2)
      return false;

   pco_instr **instrs = ralloc_array(NULL, pco_instr *, count);
   unsigned pos = 0;
   pco_foreach_instr_in_block (instr, block) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         defs[pdest->val] = (struct pair_def){ block_id, pos };
      }

      instrs[pos++] = instr;
   }

   for (unsigned i = 0; i < count; ++i) {
      pco_instr *a = instrs[i];
      if (!a || !can_pair(a))
         continue;

      /* a can move down as long as nothing in between reads its result. */
      bool can_sink = true;
      unsigned seen = 0;

      for (unsigned j = i + 1; j < count && seen < PAIR_WINDOW; ++j) {
         pco_instr *b = instrs[j];
         if (!b)
            continue;

         if (is_barrier(b))
            break;

         ++seen;

         bool b_reads_a = reads_ssa(b, a->dest[0].val);
         if (!b_reads_a && can_pair(b)) {
            bool hoist = srcs_ready(b, defs, block_id, i);
            if (hoist || can_sink) {
               unsigned at = hoist ? i : j;
               pco_instr *pair = emit_pair(func, instrs[at], a, b);
               if (pair) {
                  defs[a->dest[0].val].pos = at;
                  defs[b->dest[0].val].pos = at;
                  instrs[i] = NULL;
                  instrs[j] = NULL;
                  instrs[at] = pair;
                  pco_instr_delete(a);
                  pco_instr_delete(b);
                  progress = true;
                  break;
               }
            }
         }

         can_sink &= !b_reads_a;
      }
   }

   ralloc_free(instrs);
   return progress;
}

static bool srcs_fit(pco_instr *instr)
{
   pco_foreach_instr_src (psrc, instr) {
      unsigned s = psrc - instr->src;
      if (!ref_src_map_valid(*psrc, PCO_IO_S0 + s, NULL))
         return false;
   }

   return true;
}

/**
 * Makes the sources of multiplies fit their slots. Legalization would do the
 * same with copies, but those can be avoided by swapping sources, and an
 * instruction that already has its copy can still be paired.
 */
static bool fit_srcs(pco_func *func, pco_block *block)
{
   struct {
      pco_ref reg;
      pco_ref copy;
   } copies[8];
   unsigned num_copies = 0;
   bool progress = false;

   pco_foreach_instr_in_block (instr, block) {
      if ((instr->op != PCO_OP_FMUL && instr->op != PCO_OP_FMAD &&
           instr->op != PCO_OP_FMAD_POS) ||
          !can_pair(instr) || instr->src[0].flr || instr->src[1].flr ||
          srcs_fit(instr)) {
         continue;
      }

      SWAP(instr->src[0], instr->src[1]);
      progress = true;
      if (srcs_fit(instr))
         continue;

      /* Both are e.g. shareds, only one of them can be used directly. */
      pco_ref *src = &instr->src[1];
      if (!pco_ref_is_ssa(*src) &&
          !ref_src_map_valid(*src, PCO_IO_S1, NULL)) {
         pco_ref reg = *src;
         reg.neg = false;
         reg.abs = false;

         pco_ref val = pco_ref_null();
         for (unsigned c = 0; c < MIN2(num_copies, ARRAY_SIZE(copies)); ++c) {
            if (pco_refs_are_equal(copies[c].reg, reg, false))
               val = copies[c].copy;
         }

         if (pco_ref_is_null(val)) {
            val = pco_ref_new_ssa32(func);

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(instr));
            pco_mov(&b, val, reg);

            unsigned c = num_copies++ % ARRAY_SIZE(copies);
            copies[c].reg = reg;
            copies[c].copy = val;
         }

         val.neg = src->neg;
         val.abs = src->abs;
         *src = val;
      }
   }

   return progress;
}

/** A two component texture coordinate that can be calculated in place. */
static bool is_coord_vec(pco_instr *instr)
{
   if (instr->op != PCO_OP_VEC || instr->num_srcs != 2 ||
       !pco_ref_is_ssa(instr->dest[0]) ||
       pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX) {
      return false;
   }

   pco_foreach_instr_src (psrc, instr) {
      if (!pco_ref_is_scalar(*psrc) || pco_ref_has_mods_set(*psrc) ||
          (!pco_ref_is_ssa(*psrc) && !is_ro_reg(*psrc))) {
         return false;
      }
   }

   return true;
}

/**
 * \brief Calculates texture coordinates again for every sample.
 *
 * The coordinates have to be in consecutive registers. When a shader samples a
 * grid, X and Y offsets are shared by several samples, so each pair has to be
 * copied together. An instruction group can do two additions instead of two
 * copies, so calculating the shared values up front doesn't save anything.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_remat_coords(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_PAIR))
      return false;

   pco_foreach_func_in_shader (func, shader) {
      unsigned num_ssa = func->next_ssa;
      unsigned *uses = rzalloc_array_size(NULL, sizeof(*uses), num_ssa);
      unsigned *vec_uses = rzalloc_array_size(uses, sizeof(*uses), num_ssa);
      bool *not_coords = rzalloc_array_size(uses, sizeof(bool), num_ssa);
      pco_instr **writes = rzalloc_array_size(uses, sizeof(*writes), num_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ++uses[psrc->val];
            if (instr->op != PCO_OP_SMP)
               not_coords[psrc->val] = true;
         }

         pco_foreach_phi_src_in_instr (phi_src, instr) {
            if (pco_ref_is_ssa(phi_src->ref)) {
               ++uses[phi_src->ref.val];
               not_coords[phi_src->ref.val] = true;
            }
         }

         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            ++uses[pif->cond.val];
      }

      pco_foreach_instr_in_func (instr, func) {
         if (!is_coord_vec(instr) || not_coords[instr->dest[0].val])
            continue;

         pco_foreach_instr_src_ssa (psrc, instr) {
            ++vec_uses[psrc->val];
         }
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         if (!is_coord_vec(instr) || not_coords[instr->dest[0].val])
            continue;

         /* Values that are not used for anything else are worth it. */
         pco_instr *defs[2] = { NULL, NULL };
         bool any = false;
         pco_foreach_instr_src_ssa (psrc, instr) {
            pco_instr *def = writes[psrc->val];
            if (def && can_pair(def) && def->op != PCO_OP_FMAD_POS &&
                def->parent_block == instr->parent_block &&
                uses[psrc->val] > 1 && uses[psrc->val] == vec_uses[psrc->val]) {
               defs[psrc - instr->src] = def;
               any = true;
            }
         }

         if (!any)
            continue;

         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         for (unsigned s = 0; s < 2; ++s) {
            pco_ref src = instr->src[s];
            pco_instr *def = defs[s];
            struct mad_srcs mad;

            /* Already calculated just for this sample. */
            if (!def && pco_ref_is_ssa(src) && uses[src.val] == 1)
               continue;

            pco_ref val = pco_ref_new_ssa32(func);
            if (def && to_mad(def, &mad)) {
               pco_fmad(&b,
                        val,
                        mad.src[0],
                        mad.src[1],
                        mad.src[2],
                        .sat = mad.sat);
            } else {
               /* A copy that can share a group. */
               pco_fadd(&b, val, src, pco_nzero);
            }

            instr->src[s] = val;
         }

         progress = true;
      }

      ralloc_free(uses);
   }

   return progress;
}

/**
 * \brief Pairs independent float ALU instructions.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_pair_alu(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_PAIR))
      return false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         progress |= fit_srcs(func, block);
      }

      struct pair_def *defs =
         rzalloc_array_size(NULL, sizeof(*defs), func->next_ssa);

      pco_foreach_block_in_func (block, func) {
         progress |= pair_block(func, block, defs);
      }

      ralloc_free(defs);
   }

   return progress;
}

/** The x of a max(x, 0), or a null reference. */
static pco_ref max_zero_src(pco_instr *instr)
{
   if (instr->op != PCO_OP_MAX || pco_instr_get_rpt(instr) > 1 ||
       pco_instr_get_tst_type_main(instr) != PCO_TST_TYPE_MAIN_F32 ||
       pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
       pco_instr_get_olchk(instr) || pco_instr_get_end(instr) ||
       pco_instr_get_atom(instr) || !pco_ref_is_ssa(instr->dest[0])) {
      return pco_ref_null();
   }

   for (unsigned s = 0; s < 2; ++s) {
      if (pco_ref_is_ssa(instr->src[s]) &&
          !pco_ref_has_mods_set(instr->src[s]) &&
          pco_refs_are_equal(instr->src[!s], pco_zero, false)) {
         return instr->src[s];
      }
   }

   return pco_ref_null();
}

/**
 * \brief Folds fadd.sat(x, 0) and max(x, 0) into the instruction that computes
 * x.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_fold_sat(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_PAIR))
      return false;

   pco_foreach_func_in_shader (func, shader) {
      unsigned *uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);
      pco_instr **writes =
         rzalloc_array_size(uses, sizeof(*writes), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ++uses[psrc->val];
         }

         pco_foreach_phi_src_in_instr (phi_src, instr) {
            if (pco_ref_is_ssa(phi_src->ref))
               ++uses[phi_src->ref.val];
         }
      }

      pco_foreach_vreg_ssa_if_in_func (pif, func) {
         if (pco_ref_is_ssa(pif->cond))
            ++uses[pif->cond.val];
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         pco_ref pos_src = max_zero_src(instr);
         if (!pco_ref_is_null(pos_src)) {
            pco_instr *def = writes[pos_src.val];
            struct mad_srcs mad;
            if (!def || uses[pos_src.val] != 1 || !can_pair(def) ||
                def->op == PCO_OP_FMAD_POS || pco_instr_get_sat(def) ||
                def->parent_block != instr->parent_block ||
                !to_mad(def, &mad)) {
               continue;
            }

            pco_builder b =
               pco_builder_create(func, pco_cursor_before_instr(def));
            writes[instr->dest[0].val] = pco_fmad_pos(&b,
                                                      instr->dest[0],
                                                      mad.src[0],
                                                      mad.src[1],
                                                      mad.src[2]);
            pco_instr_delete(def);
            pco_instr_delete(instr);
            progress = true;
            continue;
         }

         if (instr->op != PCO_OP_FADD || !is_plain_alu(instr) ||
             !pco_instr_get_sat(instr) || !pco_ref_is_ssa(instr->dest[0]) ||
             !pco_ref_is_ssa(instr->src[0]) ||
             pco_ref_has_mods_set(instr->src[0]) ||
             !pco_refs_are_equal(instr->src[1], pco_zero, false)) {
            continue;
         }

         pco_instr *def = writes[instr->src[0].val];
         if (!def || uses[instr->src[0].val] != 1 || !is_plain_alu(def) ||
             def->op == PCO_OP_FMAD_POS || pco_instr_get_sat(def) ||
             def->parent_block != instr->parent_block) {
            continue;
         }

         def->dest[0] = instr->dest[0];
         pco_instr_set_sat(def, true);
         writes[def->dest[0].val] = def;
         pco_instr_delete(instr);
         progress = true;
      }

      ralloc_free(uses);
   }

   return progress;
}

static inline bool is_pixout(pco_ref ref)
{
   return pco_ref_is_reg(ref) &&
          pco_ref_get_reg_class(ref) == PCO_REG_CLASS_PIXOUT;
}

/** Copies between a temp and a pixel output without any modifiers. */
static inline bool is_plain_copy(pco_instr *instr)
{
   return (instr->op == PCO_OP_MOV || instr->op == PCO_OP_MBYP) &&
          pco_instr_get_rpt(instr) <= 1 &&
          pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX &&
          !pco_ref_has_mods_set(instr->src[0]);
}

/** Whether pixel outputs can be read after an instruction instead of before. */
static bool keeps_pixouts(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_MOV:
   case PCO_OP_MBYP:
   case PCO_OP_MOVI32:
   case PCO_OP_COMP:
   case PCO_OP_VEC:
   case PCO_OP_UNPCK:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
      break;

   default:
      return false;
   }

   pco_foreach_instr_dest (pdest, instr) {
      if (!pco_ref_is_ssa(*pdest))
         return false;
   }

   return true;
}

/**
 * \brief Makes (un)packs access pixel outputs directly.
 *
 * Reads are only moved across instructions that don't write pixel outputs or
 * give feedback, writes are only moved to the instruction before them.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt_pixout(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_PIXOUT) || shader->stage != MESA_SHADER_FRAGMENT)
      return false;

   pco_foreach_func_in_shader (func, shader) {
      unsigned *uses = rzalloc_array_size(NULL, sizeof(*uses), func->next_ssa);

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ++uses[psrc->val];
         }

         pco_foreach_phi_src_in_instr (phi_src, instr) {
            if (pco_ref_is_ssa(phi_src->ref))
               ++uses[phi_src->ref.val];
         }
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         if (!is_plain_copy(instr))
            continue;

         pco_ref dest = instr->dest[0];
         pco_ref src = instr->src[0];

         if (is_pixout(src) && pco_ref_is_ssa(dest) && uses[dest.val] == 1) {
            /* temp = pixout; ... = unpck(temp) */
            pco_instr *next = pco_next_instr(instr);
            while (next && next->parent_block == instr->parent_block &&
                   !reads_ssa(next, dest.val) && keeps_pixouts(next)) {
               next = pco_next_instr(next);
            }

            if (!next || next->parent_block != instr->parent_block ||
                next->op != PCO_OP_UNPCK || !pco_ref_is_ssa(next->src[0]) ||
                next->src[0].val != dest.val ||
                pco_instr_get_exec_cnd(next) != PCO_EXEC_CND_E1_ZX) {
               continue;
            }

            pco_ref repl = src;
            repl.elem = next->src[0].elem;
            next->src[0] = repl;
            pco_instr_set_olchk(next, pco_instr_get_olchk(instr));
            pco_instr_delete(instr);
            progress = true;
         } else if (is_pixout(dest) && pco_ref_is_ssa(src) &&
                    uses[src.val] == 1) {
            /* temp = pck(...); pixout = temp */
            pco_instr *prev = pco_prev_instr(instr);
            if (!prev || prev->parent_block != instr->parent_block ||
                prev->op != PCO_OP_PCK || !pco_ref_is_ssa(prev->dest[0]) ||
                prev->dest[0].val != src.val ||
                pco_instr_get_exec_cnd(prev) != PCO_EXEC_CND_E1_ZX) {
               continue;
            }

            prev->dest[0] = dest;
            pco_instr_set_olchk(prev, pco_instr_get_olchk(instr));
            pco_instr_delete(instr);
            progress = true;
         }
      }

      ralloc_free(uses);
   }

   return progress;
}
