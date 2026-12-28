/*
 * Copyright © 2026 Mesa contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_nir_factor.c
 *
 * \brief Factors out common products.
 *
 * Lighting usually multiplies every channel of a colour by the same values:
 * (r * k) * x, (g * k) * x, (b * k) * x. Calculate k * x once instead, so that
 * one multiplication is left for each channel.
 */

#include "nir.h"
#include "nir_builder.h"
#include "pco_internal.h"

#include <stdbool.h>

/** Limits the work for blocks with lots of products. */
#define MAX_PRODUCTS 128

/** outer = (inner.src[!k] * inner.src[k]) * x */
struct product {
   nir_alu_instr *outer;
   nir_alu_instr *inner;
   unsigned x; /** Source of outer that isn't inner. */
   bool done;
};

static bool can_reassociate(const nir_alu_instr *alu)
{
   return alu->op == nir_op_fmul && alu->def.num_components == 1 &&
          alu->def.bit_size == 32 && !nir_alu_instr_is_exact(alu) &&
          !(alu->fp_math_ctrl & (nir_fp_preserve_inf | nir_fp_preserve_nan));
}

static bool same_value(nir_scalar a, nir_scalar b)
{
   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);

   return nir_scalar_equal(a, b);
}

static nir_scalar get_src(nir_alu_instr *alu, unsigned s)
{
   return nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), s);
}

static bool factor_block(nir_builder *b, nir_block *block)
{
   struct product products[MAX_PRODUCTS];
   unsigned count = 0;
   bool progress = false;

   nir_foreach_instr (instr, block) {
      if (instr->type != nir_instr_type_alu || count == MAX_PRODUCTS)
         continue;

      nir_alu_instr *outer = nir_instr_as_alu(instr);
      if (!can_reassociate(outer))
         continue;

      for (unsigned s = 0; s < 2; ++s) {
         nir_alu_instr *inner = nir_src_as_alu(outer->src[s].src);
         if (!inner || !can_reassociate(inner) ||
             !list_is_singular(&inner->def.uses))
            continue;

         products[count++] = (struct product){
            .outer = outer,
            .inner = inner,
            .x = !s,
         };
         break;
      }
   }

   for (unsigned i = 0; i < count; ++i) {
      if (products[i].done)
         continue;

      nir_scalar x = get_src(products[i].outer, products[i].x);

      for (unsigned k = 0; k < 2; ++k) {
         nir_scalar factor = get_src(products[i].inner, k);
         nir_def *common = NULL;

         for (unsigned j = i + 1; j < count; ++j) {
            if (products[j].done ||
                !same_value(x, get_src(products[j].outer, products[j].x)))
               continue;

            unsigned l = 0;
            while (l < 2 &&
                   !same_value(factor, get_src(products[j].inner, l)))
               ++l;

            if (l == 2)
               continue;

            /* The first one is used by all others, so put it there. */
            if (!common) {
               b->cursor = nir_before_instr(&products[i].outer->instr);
               common = nir_fmul(b,
                                 nir_mov_scalar(b, factor),
                                 nir_mov_scalar(b, x));
            }

            b->cursor = nir_before_instr(&products[j].outer->instr);
            nir_def *rest = nir_mov_scalar(b, get_src(products[j].inner, !l));
            nir_def_rewrite_uses(&products[j].outer->def,
                                 nir_fmul(b, rest, common));
            products[j].done = true;
         }

         if (!common)
            continue;

         b->cursor = nir_before_instr(&products[i].outer->instr);
         nir_def *rest = nir_mov_scalar(b, get_src(products[i].inner, !k));
         nir_def_rewrite_uses(&products[i].outer->def,
                              nir_fmul(b, rest, common));
         products[i].done = true;
         progress = true;
         break;
      }
   }

   return progress;
}

/**
 * \brief Factors out common products.
 *
 * \param[in,out] shader NIR shader, has to be scalar.
 * \return True if the pass made progress.
 */
bool pco_nir_factor(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl (impl, shader) {
      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      nir_foreach_block (block, impl)
         impl_progress |= factor_block(&b, block);

      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }

   return progress;
}
