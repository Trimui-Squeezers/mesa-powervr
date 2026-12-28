/*
 * Copyright © 2026 Mesa contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_itrsmp.c
 *
 * \brief Merges the iteration of texture coordinates into texture samples.
 *
 * ITRSMP iterates coordinates and samples a texture with them. It's a control
 * instruction, so it doesn't take an ALU group like SMP does, there is no need
 * to wait for the coordinates, and they don't occupy temps.
 */

#include "hwdef/rogue_hw_defs.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/ralloc.h"

#include <stdbool.h>

/** Offsets are encoded in 6 bits, in multiples of 4. */
static inline bool offset_fits(pco_ref ref, enum pco_reg_class reg_class)
{
   return pco_ref_is_reg(ref) && pco_ref_get_reg_class(ref) == reg_class &&
          !pco_ref_has_mods_set(ref) && !(pco_ref_get_reg_index(ref) % 4) &&
          pco_ref_get_reg_index(ref) < 256;
}

/** Finds the iteration that a component comes from. */
static pco_instr *
find_iteration(pco_instr **writes, pco_ref ref, unsigned chan, unsigned *offset)
{
   while (pco_ref_is_ssa(ref) && !pco_ref_has_mods_set(ref)) {
      pco_instr *instr = writes[ref.val];
      if (!instr)
         return NULL;

      switch (instr->op) {
      case PCO_OP_DITRP:
         *offset = chan;
         return instr;

      case PCO_OP_COMP:
         chan = pco_ref_get_imm(instr->src[1]);
         ref = instr->src[0];
         break;

      case PCO_OP_VEC: {
         bool found = false;
         if (pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX)
            return NULL;

         pco_foreach_instr_src (psrc, instr) {
            unsigned chans = pco_ref_get_chans(*psrc);
            if (chan < chans) {
               ref = *psrc;
               found = true;
               break;
            }
            chan -= chans;
         }

         if (!found)
            return NULL;
         break;
      }

      default:
         return NULL;
      }
   }

   return NULL;
}

static bool try_merge(pco_func *func, pco_instr **writes, pco_instr *smp)
{
   if (smp->op != PCO_OP_SMP ||
       pco_instr_get_exec_cnd(smp) != PCO_EXEC_CND_E1_ZX ||
       pco_instr_get_olchk(smp) ||
       pco_instr_get_end(smp) || pco_instr_get_atom(smp) ||
       pco_instr_get_dim(smp) != PCO_DIM_2D ||
       pco_instr_get_lod_mode(smp) != PCO_LOD_MODE_NORMAL ||
       pco_instr_get_sb_mode(smp) != PCO_SB_MODE_NONE ||
       pco_instr_get_mcu_cache_mode_ld(smp) != PCO_MCU_CACHE_MODE_LD_NORMAL ||
       pco_instr_get_schedswap(smp) != PCO_SCHEDSWAP_NONE ||
       pco_instr_get_pplod(smp) || pco_instr_get_proj(smp) ||
       pco_instr_get_tao(smp) || pco_instr_get_soo(smp) ||
       pco_instr_get_sno(smp) || pco_instr_get_nncoords(smp) ||
       pco_instr_get_array(smp) || pco_instr_get_integer(smp) ||
       pco_instr_get_f16(smp))
      return false;

   pco_ref tex_state = smp->src[1];
   pco_ref data = smp->src[2];
   pco_ref smp_state = smp->src[3];

   if (!pco_ref_is_ssa(smp->dest[0]) || !pco_ref_is_null(smp->src[4]) ||
       !offset_fits(tex_state, PCO_REG_CLASS_SHARED) ||
       !offset_fits(smp_state, PCO_REG_CLASS_SHARED))
      return false;

   unsigned offset[2];
   pco_instr *itr[2];
   for (unsigned c = 0; c < 2; ++c) {
      itr[c] = find_iteration(writes, data, c, &offset[c]);
      if (!itr[c] ||
          pco_instr_get_exec_cnd(itr[c]) != PCO_EXEC_CND_E1_ZX ||
          pco_instr_get_itr_mode(itr[c]) == PCO_ITR_MODE_CENTROID ||
          pco_instr_get_sat(itr[c]) || pco_instr_get_f16(itr[c]) ||
          !pco_ref_is_reg(itr[c]->src[1]) || !pco_ref_is_reg(itr[c]->src[2]))
         return false;
   }

   /* The coordinates have to be iterated from consecutive coefficient sets. */
   pco_ref coeffs = itr[0]->src[1];
   pco_ref wcoeffs = itr[0]->src[2];
   unsigned index =
      pco_ref_get_reg_index(coeffs) + offset[0] * ROGUE_USC_COEFFICIENT_SET_SIZE;
   if (pco_ref_get_reg_index(itr[1]->src[1]) +
             offset[1] * ROGUE_USC_COEFFICIENT_SET_SIZE !=
          index + ROGUE_USC_COEFFICIENT_SET_SIZE ||
       !pco_refs_are_equal(wcoeffs, itr[1]->src[2], false) ||
       pco_instr_get_itr_mode(itr[0]) != pco_instr_get_itr_mode(itr[1]))
      return false;

   coeffs = pco_ref_hwreg_vec(index,
                              PCO_REG_CLASS_COEFF,
                              2 * ROGUE_USC_COEFFICIENT_SET_SIZE);
   if (!offset_fits(coeffs, PCO_REG_CLASS_COEFF) ||
       !offset_fits(wcoeffs, PCO_REG_CLASS_COEFF))
      return false;

   pco_builder b = pco_builder_create(func, pco_cursor_before_instr(smp));
   pco_instr *itrsmp = pco_itrsmpp(&b,
                                   smp->dest[0],
                                   smp->src[0],
                                   coeffs,
                                   tex_state,
                                   wcoeffs,
                                   smp_state,
                                   smp->src[5],
                                   .itr_mode = pco_instr_get_itr_mode(itr[0]),
                                   .dim = PCO_DIM_2D,
                                   .fcnorm = pco_instr_get_fcnorm(smp));
   writes[smp->dest[0].val] = itrsmp;
   pco_instr_delete(smp);

   return true;
}

/**
 * \brief Merges the iteration of texture coordinates into texture samples.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt_itrsmp(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_ITRSMP) || shader->stage != MESA_SHADER_FRAGMENT ||
       !PVR_HAS_FEATURE(shader->ctx->dev_info, usc_itrsmp_enhanced))
      return false;

   pco_foreach_func_in_shader (func, shader) {
      pco_instr **writes =
         rzalloc_array_size(NULL, sizeof(*writes), func->next_ssa);

      pco_foreach_instr_in_func_safe (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            writes[pdest->val] = instr;
         }

         progress |= try_merge(func, writes, instr);
      }

      ralloc_free(writes);
   }

   return progress;
}
