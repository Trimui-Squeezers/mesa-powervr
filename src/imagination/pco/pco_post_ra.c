/*
 * Copyright © 2026 Mesa contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_post_ra.c
 *
 * \brief PCO optimizations on allocated registers.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/bitset.h"
#include "util/macros.h"

#include <stdbool.h>

#define MAX_TEMPS 256

struct pending {
   bool any;
   BITSET_DECLARE(written, MAX_TEMPS); /** Results that aren't there yet. */
   BITSET_DECLARE(read, MAX_TEMPS); /** Sources that may not be read yet. */
};

static bool ref_range(pco_instr *instr, pco_ref ref, unsigned *lo, unsigned *hi)
{
   if (!pco_ref_is_reg(ref) || !pco_ref_is_temp(ref))
      return false;

   const struct pco_op_info *info = &pco_op_info[instr->op];
   unsigned count = pco_ref_get_chans(ref);
   if (info->mods & BITFIELD64_BIT(PCO_OP_MOD_RPT))
      count = MAX2(count, pco_instr_get_rpt(instr));

   *lo = pco_ref_get_reg_index(ref);
   *hi = MIN2(*lo + count, MAX_TEMPS) - 1;
   return true;
}

static bool conflicts(pco_instr *instr, struct pending *pending)
{
   unsigned lo, hi;

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_idx_reg(*pdest))
         return true;

      if (ref_range(instr, *pdest, &lo, &hi) &&
          (BITSET_TEST_RANGE(pending->written, lo, hi) ||
           BITSET_TEST_RANGE(pending->read, lo, hi))) {
         return true;
      }
   }

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_idx_reg(*psrc))
         return true;

      if (ref_range(instr, *psrc, &lo, &hi) &&
          BITSET_TEST_RANGE(pending->written, lo, hi)) {
         return true;
      }
   }

   return false;
}

/** Whether other instructions can run while waiting for this one. */
static bool can_defer(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_SMP:
   case PCO_OP_DITR:
   case PCO_OP_DITRP:
   case PCO_OP_ITRSMPP:
      break;

   default:
      return false;
   }

   return pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX;
}

/** Whether the instruction is known not to care about pending results. */
static bool is_transparent(pco_instr *instr)
{
   switch (instr->op) {
   case PCO_OP_MOV:
   case PCO_OP_MBYP:
   case PCO_OP_MBYP2:
   case PCO_OP_MOVI32:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FMAD2:
   case PCO_OP_FMAD_POS:
   case PCO_OP_FMAD2_POS:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FLOG:
   case PCO_OP_FEXP:
   case PCO_OP_PCK:
   case PCO_OP_PCK_PROG:
   case PCO_OP_UNPCK:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_CSEL:
   case PCO_OP_CMP_SEL:
   case PCO_OP_CMP_SELZ:
   case PCO_OP_FADD_CSEL:
      return true;

   default:
      return can_defer(instr);
   }
}

static bool defer_waits(pco_func *func, pco_block *block)
{
   struct pending pending = { 0 };
   pco_ref drc = pco_ref_null();
   bool progress = false;
   unsigned lo, hi;

   pco_foreach_instr_in_block_safe (instr, block) {
      if (instr->op == PCO_OP_WDF) {
         pco_instr *prev = pco_prev_instr(instr);

         if (prev && prev->parent_block == block && can_defer(prev) &&
             pco_ref_is_drc(instr->src[0]) &&
             (!pending.any || pco_ref_get_drc(instr->src[0]) ==
                                 pco_ref_get_drc(drc))) {
            pco_foreach_instr_dest (pdest, prev) {
               if (ref_range(prev, *pdest, &lo, &hi))
                  BITSET_SET_RANGE(pending.written, lo, hi);
            }

            pco_foreach_instr_src (psrc, prev) {
               if (ref_range(prev, *psrc, &lo, &hi))
                  BITSET_SET_RANGE(pending.read, lo, hi);
            }

            pending.any = true;
            drc = instr->src[0];
            pco_instr_delete(instr);
            progress = true;
            continue;
         }
      }

      if (!pending.any)
         continue;

      if (!is_transparent(instr) || conflicts(instr, &pending)) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));
         pco_wdf(&b, drc);
         pending = (struct pending){ 0 };
      }
   }

   if (pending.any) {
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(block));
      pco_wdf(&b, drc);
   }

   return progress;
}

static bool is_copy(pco_instr *instr)
{
   if (instr->op != PCO_OP_MBYP || pco_instr_get_rpt(instr) > 1 ||
       pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
       pco_instr_get_olchk(instr) || pco_instr_get_atom(instr) ||
       pco_instr_get_end(instr) || pco_ref_has_mods_set(instr->src[0])) {
      return false;
   }

   pco_ref dest = instr->dest[0];
   pco_ref src = instr->src[0];

   return pco_ref_is_reg(dest) && pco_ref_is_temp(dest) &&
          pco_ref_is_reg(src) &&
          (pco_ref_is_temp(src) ||
           pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED);
}

/** Unlike pco_next_instr() this doesn't continue in the next block. */
static inline pco_instr *next_in_block(pco_instr *instr)
{
   return pco_is_last_instr(instr) ? NULL : pco_next_instr(instr);
}

/** Whether this waits for nothing but the instruction before it. */
static bool is_wait_for_prev(pco_instr *instr)
{
   if (instr->op != PCO_OP_WDF)
      return false;

   pco_instr *prev = pco_prev_instr(instr);
   return prev && prev->parent_block == instr->parent_block && can_defer(prev);
}

/** Whether the copy can be moved up across an instruction. */
static bool can_hoist_copy(pco_instr *copy, pco_instr *instr)
{
   unsigned dest = pco_ref_get_reg_index(copy->dest[0]);
   unsigned lo, hi;

   /* The registers are checked when moving across the instruction itself. */
   if (is_wait_for_prev(instr))
      return true;

   if (!is_transparent(instr))
      return false;

   pco_foreach_instr_dest (pdest, instr) {
      if (pco_ref_is_idx_reg(*pdest))
         return false;

      if (!ref_range(instr, *pdest, &lo, &hi))
         continue;

      if (dest >= lo && dest <= hi)
         return false;

      if (pco_ref_is_temp(copy->src[0]) &&
          pco_ref_get_reg_index(copy->src[0]) >= lo &&
          pco_ref_get_reg_index(copy->src[0]) <= hi) {
         return false;
      }
   }

   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_is_idx_reg(*psrc))
         return false;

      if (ref_range(instr, *psrc, &lo, &hi) && dest >= lo && dest <= hi)
         return false;
   }

   return true;
}

/** How far to look for a second copy. */
#define COPY_WINDOW 32

/** Two copies fit into one instruction group. */
static bool pair_copies(pco_func *func, pco_block *block)
{
   bool progress = false;

   for (pco_instr *instr = pco_first_instr(block), *next; instr; instr = next) {
      next = next_in_block(instr);
      if (!is_copy(instr))
         continue;

      /* The waits are still right after the instructions that they are for, so
       * nothing is pending at instr.
       */
      pco_instr *other = NULL;
      unsigned dist = 0;
      for (pco_instr *it = next; it && dist < COPY_WINDOW;
           it = next_in_block(it), ++dist) {
         if (!is_transparent(it) && !is_wait_for_prev(it))
            break;

         if (!is_copy(it))
            continue;

         bool ok = true;
         for (pco_instr *p = instr; ok && p != it; p = next_in_block(p))
            ok = can_hoist_copy(it, p);

         if (ok) {
            other = it;
            break;
         }
      }

      if (!other)
         continue;

      if (next == other)
         next = next_in_block(other);

      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      pco_mbyp2(&b,
                instr->dest[0],
                other->dest[0],
                instr->src[0],
                other->src[0]);
      pco_instr_delete(instr);
      pco_instr_delete(other);
      progress = true;
   }

   return progress;
}

static bool is_uvsw_write(pco_instr *instr)
{
   if (instr->op != PCO_OP_UVSW_WRITE ||
       pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX ||
       !pco_ref_is_reg(instr->src[0]) || pco_ref_has_mods_set(instr->src[0])) {
      return false;
   }

   enum pco_reg_class reg_class = pco_ref_get_reg_class(instr->src[0]);
   return reg_class == PCO_REG_CLASS_TEMP ||
          reg_class == PCO_REG_CLASS_SHARED || reg_class == PCO_REG_CLASS_VTXIN;
}

/** Writes consecutive registers to consecutive vertex outputs in one go. */
static bool merge_uvsw_writes(pco_func *func, pco_block *block)
{
   bool progress = false;

   for (pco_instr *instr = pco_first_instr(block), *next; instr; instr = next) {
      next = next_in_block(instr);
      if (!is_uvsw_write(instr))
         continue;

      pco_ref src = instr->src[0];
      unsigned count = MAX2(pco_instr_get_rpt(instr), 1);
      unsigned merged = 0;

      while (next && is_uvsw_write(next)) {
         unsigned next_count = MAX2(pco_instr_get_rpt(next), 1);
         if (count + next_count > 4 ||
             pco_ref_get_reg_class(next->src[0]) != pco_ref_get_reg_class(src) ||
             pco_ref_get_reg_index(next->src[0]) !=
                pco_ref_get_reg_index(src) + count ||
             pco_ref_get_imm(next->src[1]) !=
                pco_ref_get_imm(instr->src[1]) + count) {
            break;
         }

         pco_instr *del = next;
         next = next_in_block(next);
         pco_instr_delete(del);
         count += next_count;
         ++merged;
      }

      if (!merged)
         continue;

      instr->src[0] = pco_ref_hwreg_vec(pco_ref_get_reg_index(src),
                                        pco_ref_get_reg_class(src),
                                        count);
      pco_instr_set_rpt(instr, count);
      progress = true;
   }

   return progress;
}

/**
 * \brief Waits for texture and iteration results only when they are needed,
 * pairs copies and merges vertex output writes.
 *
 * Waits are placed using the allocated registers, so they also cover registers
 * that got reused for something else.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_post_ra_opt(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_POST_RA))
      return false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         progress |= pair_copies(func, block);
         progress |= defer_waits(func, block);
         progress |= merge_uvsw_writes(func, block);
      }
   }

   return progress;
}
