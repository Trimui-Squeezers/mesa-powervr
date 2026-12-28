/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_schedule.c
 *
 * \brief PCO instruction scheduling pass.
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/ralloc.h"

#include <stdbool.h>

/**
 * \brief Schedules instructions and inserts waits.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule(pco_shader *shader)
{
   bool progress = false;
   pco_builder b;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op == PCO_OP_WDF || instr->op == PCO_OP_IDF)
            continue;

         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_drc(*psrc))
               continue;

            b = pco_builder_create(func, pco_cursor_after_instr(instr));

            if ((instr->op == PCO_OP_ST32 || instr->op == PCO_OP_ST32_REGBL) &&
                pco_instr_get_idf(instr)) {
               pco_ref addr = pco_ref_chans(instr->src[3], 2);
               pco_idf(&b, *psrc, addr);
               pco_instr_set_idf(instr, false);
            }

            pco_wdf(&b, *psrc);

            progress = true;
            break;
         }
      }
   }

   return progress;
}

/** Moves an iteration and its components after another instruction. */
static void
move_iteration(pco_func *func, pco_instr *ditr, pco_instr *after)
{
   pco_ref dest = ditr->dest[0];

   list_del(&ditr->link);
   pco_builder b = pco_builder_create(func, pco_cursor_after_instr(after));
   pco_builder_insert_instr(&b, ditr);

   pco_foreach_instr_in_block_safe (instr, ditr->parent_block) {
      if (instr->op == PCO_OP_COMP && pco_ref_is_ssa(instr->src[0]) &&
          instr->src[0].val == dest.val) {
         list_del(&instr->link);
         pco_builder_insert_instr(&b, instr);
      }
   }
}

/**
 * \brief Iterates texture coordinates while the previous sample is in flight.
 *
 * Done just before they are used, they would need another wait, and done at the
 * start of the shader they would occupy temps.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_schedule_iterations(pco_shader *shader)
{
   bool progress = false;

   if (shader->stage != MESA_SHADER_FRAGMENT)
      return false;

   pco_foreach_func_in_shader (func, shader) {
      pco_foreach_block_in_func (block, func) {
         unsigned count = 0;
         pco_foreach_instr_in_block (instr, block) {
            count += instr->op == PCO_OP_DITRP;
         }

         if (count < 2)
            continue;

         pco_instr **ditrs = ralloc_array(NULL, pco_instr *, count);
         count = 0;
         pco_foreach_instr_in_block (instr, block) {
            if (instr->op == PCO_OP_DITRP &&
                pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX &&
                pco_ref_is_ssa(instr->dest[0]))
               ditrs[count++] = instr;
         }

         for (unsigned d = 0; d < count; ++d) {
            pco_ref dest = ditrs[d]->dest[0];
            pco_instr *last_smp = NULL;
            pco_instr *use = NULL;

            pco_foreach_instr_in_block (instr, block) {
               if (instr->op == PCO_OP_COMP)
                  continue;

               /* The coordinates either are a vector or become one. */
               pco_foreach_instr_src_ssa (psrc, instr) {
                  if (psrc->val == dest.val)
                     use = instr;
               }

               if (use)
                  break;

               if (instr->op == PCO_OP_SMP)
                  last_smp = instr;
            }

            /* Only move those that are used as a whole. */
            bool whole = use != NULL;
            pco_foreach_instr_in_block (instr, block) {
               if (instr->op != PCO_OP_COMP || instr->src[0].val != dest.val)
                  continue;

               pco_foreach_instr_in_func (user, func) {
                  pco_foreach_instr_src_ssa (psrc, user) {
                     whole &= psrc->val != instr->dest[0].val;
                  }
               }
            }

            if (!whole || !last_smp ||
                pco_prev_instr(ditrs[d]) == last_smp)
               continue;

            move_iteration(func, ditrs[d], last_smp);
            progress = true;
         }

         ralloc_free(ditrs);
      }
   }

   return progress;
}
