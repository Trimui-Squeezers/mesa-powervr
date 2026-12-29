/*
 * Copyright © 2026 Mesa contributors
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_sop.c
 *
 * \brief PCO blending and packing with 16-bit float sums of products.
 *
 * RGBA8 pixel outputs are normally blended by unpacking the destination
 * (4 cycles), several fmads, and packing the result (4 cycles). The U8MAD mode
 * of F16SOP computes four a * b + c with UNORM8 outputs in a single cycle, and
 * can use UNORM8 channels of S0 as inputs. The other sources have to be
 * packed 16-bit floats, which F16SOP can also produce (two per cycle).
 */

#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/macros.h"
#include "util/ralloc.h"

#include <stdbool.h>
#include <stdint.h>

struct sop_ctx {
   pco_func *func;
   pco_instr **defs; /** SSA index -> defining instruction. */
   pco_ref dst; /** Pixel output register. */
   pco_instr *dst_read; /** Instruction that copies dst into a temp. */
};

/** A blend source: a, sat(a), a * m or sat(a) * m. */
struct sop_src {
   pco_ref ref; /** The unmodified value. */
   pco_ref a;
   pco_ref m; /** Null if there is no factor. */
   bool sat;
};

enum sop_mode {
   SOP_PACK, /** src */
   SOP_ADD, /** src + dst */
   SOP_MUL, /** src * dst */
   SOP_SCREEN, /** src * (1 - dst) + dst */
   SOP_OVER, /** src + dst * (1 - src.a) */
   SOP_OVER_A2, /** As above, with src.a * src.a for the alpha channel. */
};

static inline bool is_simple(pco_instr *instr)
{
   return pco_instr_get_rpt(instr) <= 1 &&
          pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX;
}

static inline pco_instr *get_def(struct sop_ctx *ctx, pco_ref ref)
{
   return pco_ref_is_ssa(ref) ? ctx->defs[ref.val] : NULL;
}

/** Looks through copies and vector construction/extraction. */
static pco_ref resolve(struct sop_ctx *ctx, pco_ref ref)
{
   while (pco_ref_is_ssa(ref) && !pco_ref_has_mods_set(ref)) {
      pco_instr *def = get_def(ctx, ref);
      if (!def)
         break;

      if (def->op == PCO_OP_MOV && pco_ref_is_scalar(def->src[0]) &&
          pco_ref_is_ssa(def->src[0]) && is_simple(def)) {
         ref = def->src[0];
         continue;
      }

      if (def->op != PCO_OP_COMP)
         break;

      pco_instr *vec = get_def(ctx, def->src[0]);
      if (!vec || vec->op != PCO_OP_VEC ||
          pco_instr_get_exec_cnd(vec) != PCO_EXEC_CND_E1_ZX) {
         break;
      }

      unsigned comp = pco_ref_get_imm(def->src[1]);
      bool scalar = comp < vec->num_srcs;
      for (unsigned s = 0; scalar && s <= comp; ++s)
         scalar = pco_ref_is_scalar(vec->src[s]);

      if (!scalar)
         break;

      ref = vec->src[comp];
   }

   return ref;
}

static inline bool same(struct sop_ctx *ctx, pco_ref a, pco_ref b)
{
   return pco_refs_are_equal(resolve(ctx, a), resolve(ctx, b), false);
}

/** Values that can be read by a new instruction at the end of the block. */
static bool is_usable(pco_ref ref)
{
   if (!pco_ref_is_scalar(ref) || pco_ref_has_mods_set(ref))
      return false;

   if (pco_ref_is_ssa(ref))
      return true;

   if (!pco_ref_is_reg(ref))
      return false;

   enum pco_reg_class reg_class = pco_ref_get_reg_class(ref);
   return reg_class == PCO_REG_CLASS_CONST || reg_class == PCO_REG_CLASS_SHARED;
}

static inline bool is_u8888(pco_instr *instr)
{
   return pco_instr_get_pck_fmt(instr) == PCO_PCK_FMT_U8888 &&
          pco_instr_get_scale(instr) && !pco_instr_get_roundzero(instr) &&
          pco_instr_get_rpt(instr) == 4 &&
          pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX;
}

/** Whether ref is a given channel of the current pixel output value. */
static bool is_dst_chan(struct sop_ctx *ctx, pco_ref ref, unsigned chan)
{
   ref = resolve(ctx, ref);
   if (pco_ref_has_mods_set(ref))
      return false;

   pco_instr *comp = get_def(ctx, ref);
   if (!comp || comp->op != PCO_OP_COMP ||
       pco_ref_get_imm(comp->src[1]) != chan) {
      return false;
   }

   pco_instr *unpck = get_def(ctx, comp->src[0]);
   if (!unpck || unpck->op != PCO_OP_UNPCK || !is_u8888(unpck) ||
       (unpck->src[0].elem & ~PCO_ELEM_E0) ||
       unpck->src[0].neg || unpck->src[0].abs || unpck->src[0].flr) {
      return false;
   }

   pco_instr *mov = get_def(ctx, unpck->src[0]);
   if (!mov || (mov->op != PCO_OP_MOV && mov->op != PCO_OP_MBYP) ||
       !is_simple(mov) || !pco_refs_are_equal(mov->src[0], ctx->dst, false)) {
      return false;
   }

   ctx->dst_read = mov;
   return true;
}

static inline bool is_fop(pco_instr *instr, enum pco_op op, bool sat)
{
   return instr && instr->op == op && is_simple(instr) &&
          pco_instr_get_sat(instr) == sat &&
          (op != PCO_OP_FMAD || !pco_instr_get_lp(instr));
}

static inline bool no_mods(pco_instr *instr)
{
   pco_foreach_instr_src (psrc, instr) {
      if (pco_ref_has_mods_set(*psrc))
         return false;
   }

   return true;
}

/** Matches 1 - x. */
static bool match_one_minus(struct sop_ctx *ctx, pco_ref ref, pco_ref *x)
{
   ref = resolve(ctx, ref);
   pco_instr *add = get_def(ctx, ref);
   if (pco_ref_has_mods_set(ref) || !is_fop(add, PCO_OP_FADD, false))
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      if (!pco_refs_are_equal(add->src[!s], pco_fone, false))
         continue;

      pco_ref neg = add->src[s];
      if (neg.neg && !neg.abs && !neg.flr) {
         neg.neg = false;
         *x = resolve(ctx, neg);
         return !pco_ref_has_mods_set(*x);
      }

      if (pco_ref_has_mods_set(neg))
         return false;

      pco_instr *fneg = get_def(ctx, resolve(ctx, neg));
      if (fneg && fneg->op == PCO_OP_FNEG && is_simple(fneg)) {
         *x = resolve(ctx, fneg->src[0]);
         return !pco_ref_has_mods_set(*x);
      }
   }

   return false;
}

/** Splits off a clamp. */
static void split_sat(struct sop_ctx *ctx, struct sop_src *src)
{
   pco_instr *def = get_def(ctx, src->a);
   src->sat = false;
   if (is_fop(def, PCO_OP_FADD, true) && no_mods(def) &&
       pco_refs_are_equal(def->src[1], pco_zero, false)) {
      pco_ref a = resolve(ctx, def->src[0]);
      if (is_usable(a)) {
         src->a = a;
         src->sat = true;
      }
   }
}

static bool get_src(struct sop_ctx *ctx, pco_ref ref, struct sop_src *src)
{
   ref = resolve(ctx, ref);
   if (!is_usable(ref))
      return false;

   *src = (struct sop_src){ .ref = ref, .a = ref, .m = pco_ref_null() };

   pco_instr *mul = get_def(ctx, ref);
   if (is_fop(mul, PCO_OP_FMUL, false) && no_mods(mul)) {
      pco_ref a = resolve(ctx, mul->src[0]);
      pco_ref m = resolve(ctx, mul->src[1]);
      if (is_usable(a) && is_usable(m)) {
         src->a = a;
         src->m = m;
      }
   }

   split_sat(ctx, src);
   return true;
}

/** Product of two values that has no instruction of its own. */
static bool get_src_mul(struct sop_ctx *ctx,
                        pco_ref a,
                        pco_ref m,
                        struct sop_src *src)
{
   a = resolve(ctx, a);
   m = resolve(ctx, m);
   if (!is_usable(a) || !is_usable(m))
      return false;

   *src = (struct sop_src){ .ref = pco_ref_null(), .a = a, .m = m };
   split_sat(ctx, src);
   return true;
}

/** Matches src + dst * (1 - alpha) for a channel. */
static bool match_over(struct sop_ctx *ctx,
                       pco_ref ref,
                       unsigned chan,
                       struct sop_src *src,
                       pco_ref *alpha)
{
   ref = resolve(ctx, ref);
   pco_instr *mad = get_def(ctx, ref);
   if (pco_ref_has_mods_set(ref) || !is_fop(mad, PCO_OP_FMAD, false) ||
       !no_mods(mad)) {
      return false;
   }

   for (unsigned s = 0; s < 2; ++s) {
      if (is_dst_chan(ctx, mad->src[s], chan) &&
          match_one_minus(ctx, mad->src[!s], alpha)) {
         return get_src(ctx, mad->src[2], src);
      }
   }

   /* a * m + (dst * (1 - alpha)) */
   pco_instr *mul = get_def(ctx, resolve(ctx, mad->src[2]));
   if (!is_fop(mul, PCO_OP_FMUL, false) || !no_mods(mul))
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      if (is_dst_chan(ctx, mul->src[s], chan) &&
          match_one_minus(ctx, mul->src[!s], alpha)) {
         return get_src_mul(ctx, mad->src[0], mad->src[1], src);
      }
   }

   return false;
}

/** Matches src + dst. */
static bool
match_add(struct sop_ctx *ctx, pco_ref ref, unsigned chan, struct sop_src *src)
{
   ref = resolve(ctx, ref);
   pco_instr *def = get_def(ctx, ref);
   if (pco_ref_has_mods_set(ref) || !def)
      return false;

   if (is_fop(def, PCO_OP_FMAD, false) && no_mods(def) &&
       is_dst_chan(ctx, def->src[2], chan)) {
      return get_src_mul(ctx, def->src[0], def->src[1], src);
   }

   if (!is_fop(def, PCO_OP_FADD, false) || !no_mods(def))
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      if (is_dst_chan(ctx, def->src[s], chan))
         return get_src(ctx, def->src[!s], src);
   }

   return false;
}

/** Matches src * dst. */
static bool
match_mul(struct sop_ctx *ctx, pco_ref ref, unsigned chan, struct sop_src *src)
{
   ref = resolve(ctx, ref);
   pco_instr *def = get_def(ctx, ref);
   if (pco_ref_has_mods_set(ref) || !is_fop(def, PCO_OP_FMUL, false) ||
       !no_mods(def)) {
      return false;
   }

   for (unsigned s = 0; s < 2; ++s) {
      if (is_dst_chan(ctx, def->src[s], chan))
         return get_src(ctx, def->src[!s], src);
   }

   return false;
}

/** Matches src * (1 - dst) + dst. */
static bool match_screen(struct sop_ctx *ctx,
                         pco_ref ref,
                         unsigned chan,
                         struct sop_src *src)
{
   ref = resolve(ctx, ref);
   pco_instr *def = get_def(ctx, ref);
   pco_instr *mul = NULL;
   if (pco_ref_has_mods_set(ref) || !def)
      return false;

   if (is_fop(def, PCO_OP_FMAD, false) && no_mods(def)) {
      if (is_dst_chan(ctx, def->src[2], chan))
         mul = def;
   } else if (is_fop(def, PCO_OP_FADD, false) && no_mods(def)) {
      for (unsigned s = 0; s < 2 && !mul; ++s) {
         if (is_dst_chan(ctx, def->src[s], chan))
            mul = get_def(ctx, resolve(ctx, def->src[!s]));
      }

      if (!is_fop(mul, PCO_OP_FMUL, false) || !no_mods(mul))
         return false;
   }

   if (!mul)
      return false;

   for (unsigned s = 0; s < 2; ++s) {
      pco_ref x;
      if (match_one_minus(ctx, mul->src[s], &x) && is_dst_chan(ctx, x, chan))
         return get_src(ctx, mul->src[!s], src);
   }

   return false;
}

/** Falls back to the value as is, without folding a factor or clamp. */
static bool make_plain(struct sop_src *src)
{
   if (pco_ref_is_null(src->ref))
      return false;

   src->a = src->ref;
   src->m = pco_ref_null();
   src->sat = false;
   return true;
}

/** Whether clamping a value makes no difference. */
static bool is_clamped(struct sop_ctx *ctx, pco_ref ref, unsigned depth)
{
   if (depth > 4 || pco_ref_has_mods_set(ref))
      return false;

   if (pco_refs_are_equal(ref, pco_zero, false) ||
       pco_refs_are_equal(ref, pco_fone, false))
      return true;

   ref = resolve(ctx, ref);

   /* Immediates that have been moved to shared registers. */
   if (pco_ref_is_reg(ref) &&
       pco_ref_get_reg_class(ref) == PCO_REG_CLASS_SHARED) {
      const pco_common_data *common = &ctx->func->parent_shader->data.common;
      unsigned reg = pco_ref_get_reg_index(ref);
      if (pco_ref_has_mods_set(ref) || reg < common->imm_consts.start ||
          reg >= common->imm_consts.start + common->imm_consts.count)
         return false;

      float val = uif(common->imm_data[reg - common->imm_consts.start]);
      return val >= 0.0f && val <= 1.0f;
   }

   pco_instr *def = get_def(ctx, ref);
   if (!def || pco_ref_has_mods_set(ref) || !pco_instr_has_rpt(def) ||
       !pco_instr_has_exec_cnd(def) || !is_simple(def))
      return false;

   switch (def->op) {
   case PCO_OP_MOV:
      return is_clamped(ctx, def->src[0], depth + 1);

   case PCO_OP_MOVI32: {
      float val = uif(pco_ref_get_imm(def->src[0]));
      return val >= 0.0f && val <= 1.0f;
   }

   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
      return pco_instr_get_sat(def);

   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
      return is_clamped(ctx, def->src[1], depth + 1) &&
             is_clamped(ctx, def->src[2], depth + 1);

   case PCO_OP_CMP_SEL:
   case PCO_OP_CMP_SELZ:
      return is_clamped(ctx, def->src[2], depth + 1);

   case PCO_OP_FADD_CSEL:
      return is_clamped(ctx, def->src[2], depth + 1) &&
             is_clamped(ctx, def->src[3], depth + 1);

   default:
      return false;
   }
}

/** Gives both sources of a pair the same factor and clamping. */
static bool unify(struct sop_ctx *ctx, struct sop_src *s0, struct sop_src *s1)
{
   if (s0->sat && !s1->sat)
      s1->sat = is_clamped(ctx, s1->a, 0);
   else if (s1->sat && !s0->sat)
      s0->sat = is_clamped(ctx, s0->a, 0);

   bool has_m0 = !pco_ref_is_null(s0->m);
   bool has_m1 = !pco_ref_is_null(s1->m);

   bool compatible = s0->sat == s1->sat && has_m0 == has_m1 &&
                     (!has_m0 || pco_refs_are_equal(s0->m, s1->m, false));

   return compatible || (make_plain(s0) && make_plain(s1));
}

static pco_ref emit_f16_pair(pco_builder *b,
                             struct sop_src *s0,
                             struct sop_src *s1)
{
   pco_ref dest = pco_ref_new_ssa32(b->func);
   pco_ref m = pco_ref_is_null(s0->m) ? pco_fone : s0->m;
   pco_sop_f16(b, dest, s0->a, s1->a, m, .sat = s0->sat);
   return dest;
}

static bool lower_pack(struct sop_ctx *ctx, pco_instr *mov, pco_instr *pck)
{
   struct sop_src src[4];
   pco_ref chan[4];
   enum sop_mode mode = SOP_PACK;

   pco_instr *vec = get_def(ctx, pck->src[0]);
   if (!vec || vec->op != PCO_OP_VEC || vec->num_srcs != 4)
      return false;

   for (unsigned c = 0; c < 4; ++c) {
      chan[c] = vec->src[c];
      if (!pco_ref_is_scalar(chan[c]) || pco_ref_has_mods_set(chan[c]))
         return false;
   }

   ctx->dst_read = NULL;

   /* The alpha channel can also stay as it is, e.g. when it isn't written. */
   bool keep = is_dst_chan(ctx, chan[3], 3);
   unsigned chans = keep ? 3 : 4;

   pco_ref alpha[4];
   bool over = true, screen = true, add = true, mul = true;
   for (unsigned c = 0; c < chans && over; ++c) {
      over = match_over(ctx, chan[c], c, &src[c], &alpha[c]) &&
             pco_refs_are_equal(alpha[c], alpha[0], false);
   }

   if (over && keep) {
      if (is_usable(alpha[0]))
         mode = SOP_OVER;
      else
         over = false;
   } else if (over) {
      /* The alpha channel is limited to alpha or alpha^2 as its source. */
      struct sop_src *a = &src[3];
      bool plain = !pco_ref_is_null(a->ref) &&
                   pco_refs_are_equal(a->ref, alpha[0], false);
      bool squared = !pco_ref_is_null(a->m) && !a->sat &&
                     pco_refs_are_equal(a->m, alpha[0], false) &&
                     pco_refs_are_equal(a->a, alpha[0], false);

      /* alpha^2 where the first factor had its clamp split off. */
      if (!squared && !pco_ref_is_null(a->m) && a->sat &&
          pco_refs_are_equal(a->m, alpha[0], false)) {
         struct sop_src clamped = { .a = alpha[0] };
         split_sat(ctx, &clamped);
         squared = clamped.sat && pco_refs_are_equal(clamped.a, a->a, false);
      }

      if (!is_usable(alpha[0]) || (!plain && !squared))
         over = false;
      else
         mode = plain ? SOP_OVER : SOP_OVER_A2;
   }

   if (!over) {
      for (unsigned c = 0; c < chans && screen; ++c)
         screen = match_screen(ctx, chan[c], c, &src[c]);
   }

   if (!over && !screen) {
      for (unsigned c = 0; c < chans && add; ++c)
         add = match_add(ctx, chan[c], c, &src[c]);
   }

   if (!over && !screen && !add) {
      for (unsigned c = 0; c < chans && mul; ++c)
         mul = match_mul(ctx, chan[c], c, &src[c]);
   }

   if (!over) {
      mode = screen ? SOP_SCREEN
                    : (add ? SOP_ADD : (mul ? SOP_MUL : SOP_PACK));
   }

   if (mode == SOP_PACK) {
      for (unsigned c = 0; c < chans; ++c) {
         if (!get_src(ctx, chan[c], &src[c]))
            return false;
      }
   }

   if (mode != SOP_PACK || keep) {
      /* The destination is now read at the end of the shader. */
      if (!ctx->dst_read || ctx->dst_read->parent_block != mov->parent_block)
         return false;

      for (pco_instr *instr = ctx->dst_read; instr && instr != mov;
           instr = pco_next_instr(instr)) {
         pco_foreach_instr_dest (pdest, instr) {
            if (pco_refs_are_equal(*pdest, ctx->dst, false))
               return false;
         }
      }
   }

   /* Unused, but has to be compatible with blue. */
   if (keep)
      src[3] = src[2];

   if (!unify(ctx, &src[0], &src[1]))
      return false;

   bool alpha_factor = false;
   if (mode == SOP_OVER || mode == SOP_OVER_A2) {
      if (!pco_ref_is_null(src[2].m)) {
         if (pco_refs_are_equal(src[2].m, alpha[0], false))
            alpha_factor = true;
         else if (!make_plain(&src[2]))
            return false;
      }

      if (!alpha_factor) {
         src[3] = (struct sop_src){ .ref = alpha[0],
                                    .a = alpha[0],
                                    .m = pco_ref_null() };
         split_sat(ctx, &src[3]);
         if (!unify(ctx, &src[2], &src[3]))
            return false;
      }
   } else if (!unify(ctx, &src[2], &src[3])) {
      return false;
   }

   pco_builder b = pco_builder_create(ctx->func, pco_cursor_before_instr(mov));
   pco_ref rg = emit_f16_pair(&b, &src[0], &src[1]);
   pco_ref ba;
   if (alpha_factor) {
      ba = pco_ref_new_ssa32(ctx->func);
      pco_sop_f16_a(&b,
                    ba,
                    src[2].a,
                    alpha[0],
                    alpha[0],
                    .sat = src[2].sat);
   } else {
      ba = emit_f16_pair(&b, &src[2], &src[3]);
   }

   pco_ref dst = ctx->dst;
   bool olchk = pco_instr_get_olchk(mov) ||
                ((mode != SOP_PACK || keep) && pco_instr_get_olchk(ctx->dst_read));

   switch (mode) {
   case SOP_PACK:
      if (keep)
         pco_sop_u8_pack_keep(&b, dst, dst, rg, ba, .olchk = olchk);
      else
         pco_sop_u8_pack(&b, dst, pco_zero, rg, ba, .olchk = olchk);
      break;

   case SOP_ADD:
      if (keep)
         pco_sop_u8_add_keep(&b, dst, dst, rg, ba, .olchk = olchk);
      else
         pco_sop_u8_add(&b, dst, dst, rg, ba, .olchk = olchk);
      break;

   case SOP_MUL:
      if (keep)
         pco_sop_u8_mul_keep(&b, dst, dst, rg, ba, .olchk = olchk);
      else
         pco_sop_u8_mul(&b, dst, dst, rg, ba, .olchk = olchk);
      break;

   case SOP_SCREEN:
      if (keep)
         pco_sop_u8_screen_keep(&b, dst, dst, rg, ba, .olchk = olchk);
      else
         pco_sop_u8_screen(&b, dst, dst, rg, ba, .olchk = olchk);
      break;

   case SOP_OVER:
      if (keep)
         pco_sop_u8_over_keep(&b, dst, dst, rg, ba, .olchk = olchk);
      else
         pco_sop_u8_over(&b, dst, dst, rg, ba, .olchk = olchk);
      break;

   case SOP_OVER_A2: {
      pco_ref tmp = pco_ref_new_ssa32(ctx->func);
      pco_sop_u8_dsta(&b, tmp, dst, rg, ba, .olchk = olchk);
      pco_sop_u8_over_a2(&b, dst, tmp, rg, ba, .olchk = olchk);
      break;
   }

   default:
      UNREACHABLE("");
   }

   pco_instr_delete(mov);
   return true;
}

static bool is_f16f16(pco_instr *instr)
{
   return pco_instr_get_pck_fmt(instr) == PCO_PCK_FMT_F16F16 &&
          !pco_instr_get_scale(instr) && !pco_instr_get_roundzero(instr) &&
          pco_instr_get_rpt(instr) == 2 &&
          pco_instr_get_exec_cnd(instr) == PCO_EXEC_CND_E1_ZX;
}

/**
 * Two floats are converted in one cycle, which can also multiply and clamp
 * them. Differs from PCK for denormals (0) and values out of range (clamped).
 */
static bool lower_f16_pack(struct sop_ctx *ctx, pco_instr *mov, pco_instr *pck)
{
   struct sop_src src[2];

   pco_instr *vec = get_def(ctx, pck->src[0]);
   if (!vec || vec->op != PCO_OP_VEC || vec->num_srcs != 2)
      return false;

   for (unsigned c = 0; c < 2; ++c) {
      if (!pco_ref_is_scalar(vec->src[c]) ||
          pco_ref_has_mods_set(vec->src[c]) ||
          !get_src(ctx, vec->src[c], &src[c])) {
         return false;
      }

      /* The product would be calculated with 16 bits. */
      if (!pco_ref_is_null(src[c].m))
         make_plain(&src[c]);
   }

   if (!unify(ctx, &src[0], &src[1]))
      return false;

   pco_builder b = pco_builder_create(ctx->func, pco_cursor_before_instr(mov));
   pco_sop_f16(&b,
               ctx->dst,
               src[0].a,
               src[1].a,
               pco_fone,
               .sat = src[0].sat,
               .olchk = pco_instr_get_olchk(mov));

   pco_instr_delete(mov);
   return true;
}

/**
 * \brief Uses F16SOP to blend and pack RGBA8 pixel outputs.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_opt_sop(pco_shader *shader)
{
   bool progress = false;

   if (PCO_DEBUG(NO_SOP) || shader->stage != MESA_SHADER_FRAGMENT ||
       !PVR_HAS_FEATURE(shader->ctx->dev_info, usc_f16sop_u8)) {
      return false;
   }

   pco_foreach_func_in_shader (func, shader) {
      struct sop_ctx ctx = {
         .func = func,
         .defs = rzalloc_array_size(NULL, sizeof(*ctx.defs), func->next_ssa),
      };

      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            ctx.defs[pdest->val] = instr;
         }
      }

      pco_foreach_instr_in_func_safe (instr, func) {
         if (instr->op != PCO_OP_MOV || !is_simple(instr) ||
             !pco_ref_is_reg(instr->dest[0]) ||
             pco_ref_get_reg_class(instr->dest[0]) != PCO_REG_CLASS_PIXOUT ||
             !pco_ref_is_ssa(instr->src[0]) ||
             pco_ref_has_mods_set(instr->src[0])) {
            continue;
         }

         pco_instr *pck = get_def(&ctx, instr->src[0]);
         if (!pck || pck->op != PCO_OP_PCK ||
             pco_ref_has_mods_set(pck->src[0])) {
            continue;
         }

         ctx.dst = instr->dest[0];

         if (is_f16f16(pck)) {
            progress |= lower_f16_pack(&ctx, instr, pck);
            continue;
         }

         if (!is_u8888(pck))
            continue;

         progress |= lower_pack(&ctx, instr, pck);
      }

      ralloc_free(ctx.defs);
   }

   return progress;
}
