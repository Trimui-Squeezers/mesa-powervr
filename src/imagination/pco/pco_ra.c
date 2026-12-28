/*
 * Copyright © 2024 Imagination Technologies Ltd.
 *
 * based in part on asahi driver which is:
 * Copyright 2022 Alyssa Rosenzweig
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_ra.c
 *
 * \brief PCO register allocator.
 */

#include "hwdef/rogue_hw_utils.h"
#include "pco.h"
#include "pco_builder.h"
#include "pco_internal.h"
#include "util/bitset.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/register_allocate.h"
#include "util/sparse_array.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/** Live range of an SSA variable. */
struct live_range {
   unsigned start;
   unsigned end;
};

/** Vector override information. */
struct vec_override {
   pco_ref ref;
   unsigned offset;
};

enum pco_ra_ctx_state {
   PCO_RA_CTX_STATE_OPTIMAL,
   PCO_RA_CTX_STATE_MAXIMUM,
   PCO_RA_CTX_STATE_SPILLING,
   PCO_RA_CTX_STATE_DONE
};

typedef struct _pco_ra_ctx {
   enum pco_ra_ctx_state state;

   unsigned allocable_temps;
   unsigned allocable_vtxins;
   unsigned allocable_interns;

   unsigned temp_alloc_offset;
   unsigned spilled_temps;

   pco_ref spill_inst_addr_comps[2];
   pco_ref spill_addr_comps[2];
   pco_ref spill_data;
   pco_ref spill_offset;
   pco_ref spill_addr;
   pco_ref spill_addr_data;

   /* Temps that spilled sources are loaded to. */
   unsigned spill_load_base;
   unsigned spill_loads;
} pco_ra_ctx;

/* Base address (2), address (2), data to store, offset. */
#define PCO_RA_SPILL_FIXED_TEMPS 6U
/* Number of different spilled values an instruction can read. */
#define PCO_RA_SPILL_MAX_LOADS 4U

/**
 * \brief Checks if a vec has ssa sources that are referenced more than once.
 *
 * \param[in] vec Vec instruction.
 * \return True if the vec has ssa sources that are referenced more than once.
 */
static bool vec_has_repeated_ssas(pco_instr *vec)
{
   assert(vec->op == PCO_OP_VEC);

   pco_foreach_instr_src_ssa (psrc, vec) {
      pco_foreach_instr_src_ssa_from (psrc_inner, vec, psrc) {
         if (psrc_inner->val == psrc->val)
            return true;
      }
   }

   return false;
}

static void pco_extend_live_range(pco_ref origin,
                                  pco_ref current_ref,
                                  pco_instr *current_instr,
                                  struct hash_table_u64 *overrides,
                                  struct live_range *live_ranges)
{
   pco_foreach_instr_in_func_from (instr, current_instr) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (current_ref.val != psrc->val)
            continue;

         pco_foreach_instr_dest_ssa (pdest, instr) {
            struct vec_override *override =
               _mesa_hash_table_u64_search(overrides, pdest->val);

            if (override) {
               live_ranges[origin.val].end =
                  MAX2(live_ranges[origin.val].end,
                       live_ranges[override->ref.val].end);
               break;
            }

            live_ranges[origin.val].end =
               MAX2(live_ranges[origin.val].end, instr->index);
         }

         break;
      }
   }
}

typedef struct _pco_use {
   pco_instr *instr;
   pco_ref *ref;
} pco_use;

/**
 * Finds vectors that are consecutive components of another one and only used by
 * texture samples. They can use the temps of the other one directly.
 */
static BITSET_WORD *find_slices(pco_func *func, void *mem_ctx)
{
   unsigned num_ssas = func->next_ssa;
   BITSET_WORD *slices =
      rzalloc_array_size(mem_ctx, sizeof(*slices), BITSET_WORDS(num_ssas));
   pco_instr **comps = rzalloc_array_size(mem_ctx, sizeof(*comps), num_ssas);

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_COMP)
         comps[instr->dest[0].val] = instr;

      if (instr->op != PCO_OP_VEC || !pco_ref_is_ssa(instr->dest[0]) ||
          pco_instr_get_exec_cnd(instr) != PCO_EXEC_CND_E1_ZX)
         continue;

      pco_instr *first = NULL;
      bool slice = true;
      for (unsigned s = 0; s < instr->num_srcs && slice; ++s) {
         pco_ref src = instr->src[s];
         pco_instr *comp = pco_ref_is_ssa(src) && !pco_ref_has_mods_set(src)
                              ? comps[src.val]
                              : NULL;
         if (!s)
            first = comp;

         slice = comp && comp->src[0].val == first->src[0].val &&
                 pco_ref_get_imm(comp->src[1]) ==
                    pco_ref_get_imm(first->src[1]) + s;
      }

      if (slice)
         BITSET_SET(slices, instr->dest[0].val);
   }

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_SMP)
         continue;

      pco_foreach_instr_src_ssa (psrc, instr) {
         BITSET_CLEAR(slices, psrc->val);
      }
   }

   /* Slices of vectors that are assembled from others aren't handled. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_VEC || !pco_ref_is_ssa(instr->dest[0]) ||
          !BITSET_TEST(slices, instr->dest[0].val))
         continue;

      pco_ref parent = comps[instr->src[0].val]->src[0];
      pco_foreach_instr_in_func (other, func) {
         pco_foreach_instr_dest_ssa (pdest, other) {
            if (pdest->val == parent.val && other->op != PCO_OP_DITRP)
               BITSET_CLEAR(slices, instr->dest[0].val);
         }

         if (other->op != PCO_OP_VEC)
            continue;

         pco_foreach_instr_src_ssa (psrc, other) {
            if (psrc->val == parent.val)
               BITSET_CLEAR(slices, instr->dest[0].val);
         }
      }
   }

   return slices;
}

static bool preproc_vecs(pco_func *func)
{
   bool progress = false;
   unsigned num_ssas = func->next_ssa;

   void *mem_ctx = ralloc_context(NULL);
   BITSET_WORD *multi_use_elems = rzalloc_array_size(mem_ctx,
                                                     sizeof(*multi_use_elems),
                                                     BITSET_WORDS(num_ssas));
   struct hash_table_u64 *elem_uses = _mesa_hash_table_u64_create(mem_ctx);

   bool needs_reindex = false;
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_VEC)
         continue;

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct util_dynarray *uses =
            _mesa_hash_table_u64_search(elem_uses, psrc->val);
         if (!uses) {
            uses = rzalloc_size(elem_uses, sizeof(*uses));
            util_dynarray_init(uses, uses);
            _mesa_hash_table_u64_insert(elem_uses, psrc->val, uses);
         }

         if (uses->size > 0)
            BITSET_SET(multi_use_elems, psrc->val);

         pco_use use = {
            .instr = instr,
            .ref = psrc,
         };
         util_dynarray_append(uses, use);
      }
   }

   unsigned b;
   BITSET_FOREACH_SET (b, multi_use_elems, num_ssas) {
      struct util_dynarray *uses = _mesa_hash_table_u64_search(elem_uses, b);

      pco_instr *producer = NULL;
      pco_ref var;
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            if (pdest->val == b) {
               producer = instr;
               var = *pdest;
               break;
            }
         }

         if (producer)
            break;
      }
      assert(producer);

      pco_builder b =
         pco_builder_create(func, pco_cursor_after_instr(producer));

      util_dynarray_foreach (uses, pco_use, use) {
         b.cursor = pco_cursor_before_instr(use->instr);
         if (pco_ref_get_chans(var) <= 4) {
            pco_ref dest = pco_ref_new_ssa_clone(func, var);
            pco_mbyp(&b,
                     dest,
                     var,
                     .exec_cnd = pco_instr_has_exec_cnd(producer)
                                    ? pco_instr_get_exec_cnd(producer)
                                    : PCO_EXEC_CND_E1_ZX,
                     .rpt = pco_ref_get_chans(var));
            *use->ref = dest;
         } else {
            assert(use->instr->op == PCO_OP_VEC && producer->op == PCO_OP_VEC);

            pco_instr *instr =
               pco_instr_create(func,
                                1,
                                use->instr->num_srcs + producer->num_srcs - 1);
            instr->op = PCO_OP_VEC;

            instr->dest[0] = use->instr->dest[0];

            unsigned num_srcs = 0;
            for (unsigned s = 0; s < use->instr->num_srcs; ++s) {
               if (&use->instr->src[s] != use->ref) {
                  instr->src[num_srcs++] = use->instr->src[s];
               } else {
                  for (unsigned t = 0; t < producer->num_srcs; ++t)
                     instr->src[num_srcs++] = producer->src[t];
               }
            }

            pco_instr_set_exec_cnd(instr, pco_instr_get_exec_cnd(use->instr));
            pco_builder_insert_instr(&b, instr);

            pco_instr_delete(use->instr);
            needs_reindex = true;
         }
         progress = true;
      }
   }

   ralloc_free(mem_ctx);

   if (needs_reindex)
      pco_index(func->parent_shader, false);

   return progress;
}

typedef struct _pco_copy {
   pco_ref src;
   pco_ref dest;
   bool s1;

   bool done;
} pco_copy;

static inline bool
copy_blocked(pco_copy *copy, unsigned *temp_use_counts, unsigned lowest_temp)
{
   return temp_use_counts[pco_ref_get_temp(copy->dest) - lowest_temp] > 0;
}

static inline void
do_copy(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   if (copy->s1)
      pco_movs1(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
   else
      pco_mbyp(b, copy->dest, copy->src, .exec_cnd = exec_cnd);
}

static inline void
do_swap(pco_builder *b, enum pco_exec_cnd exec_cnd, pco_copy *copy)
{
   assert(!copy->s1);

   pco_mbyp2(b,
             copy->dest,
             pco_ref_reset_mods(copy->src),
             copy->src,
             copy->dest,
             .exec_cnd = exec_cnd);
}

static void emit_copies(pco_builder *b,
                        struct util_dynarray *copies,
                        enum pco_exec_cnd exec_cnd,
                        unsigned highest_temp,
                        unsigned lowest_temp)
{
   unsigned temp_range = highest_temp - lowest_temp + 1;
   unsigned *temp_use_counts =
      rzalloc_array_size(NULL, sizeof(*temp_use_counts), temp_range);
   pco_copy **temp_writes =
      rzalloc_array_size(NULL, sizeof(*temp_writes), temp_range);

   util_dynarray_foreach (copies, pco_copy, copy) {
      if (pco_ref_is_temp(copy->src))
         ++temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

      temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = copy;
   }

   bool progress = true;
   while (progress) {
      progress = false;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (!copy->done && !copy_blocked(copy, temp_use_counts, lowest_temp)) {
            copy->done = true;
            progress = true;
            do_copy(b, exec_cnd, copy);

            if (pco_ref_is_temp(copy->src))
               --temp_use_counts[pco_ref_get_temp(copy->src) - lowest_temp];

            temp_writes[pco_ref_get_temp(copy->dest) - lowest_temp] = NULL;
         }
      }

      if (progress)
         continue;

      util_dynarray_foreach (copies, pco_copy, copy) {
         if (copy->done)
            continue;

         if (pco_refs_are_equal(copy->src, copy->dest, true)) {
            copy->done = true;
            continue;
         }

         do_swap(b, exec_cnd, copy);
         copy->src = pco_ref_reset_mods(copy->src);

         util_dynarray_foreach (copies, pco_copy, blocking) {
            if (blocking->done)
               continue;

            if (pco_ref_is_temp(blocking->src) &&
                pco_ref_get_temp(blocking->src) >=
                   pco_ref_get_temp(copy->dest) &&
                pco_ref_get_temp(blocking->src) <
                   (pco_ref_get_temp(copy->dest) + 1)) {
               blocking->src = pco_ref_offset(blocking->src,
                                              pco_ref_get_temp(copy->src) -
                                                 pco_ref_get_temp(copy->dest));
            }
         }

         copy->done = true;
      }
   }

   util_dynarray_foreach (copies, pco_copy, copy) {
      assert(copy->done);
   }

   ralloc_free(temp_writes);
   ralloc_free(temp_use_counts);
}

static void setup_spill_base(pco_shader *shader,
                             pco_ref spill_inst_addr_comps[2])
{
   pco_func *entry = pco_entrypoint(shader);
   pco_block *first_block = pco_func_first_block(entry);
   pco_builder b =
      pco_builder_create(entry, pco_cursor_before_block(first_block));

   assert(shader->data.common.spill_info.count > 0);
   unsigned base_addr_lo_idx = shader->data.common.spill_info.start;
   unsigned base_addr_hi_idx = shader->data.common.spill_info.start + 1;
   unsigned block_size_idx = shader->data.common.spill_info.start + 2;

   pco_ref base_addr_lo = pco_ref_hwreg(base_addr_lo_idx, PCO_REG_CLASS_SHARED);
   pco_ref base_addr_hi = pco_ref_hwreg(base_addr_hi_idx, PCO_REG_CLASS_SHARED);
   pco_ref block_size = pco_ref_hwreg(block_size_idx, PCO_REG_CLASS_SHARED);
   pco_ref local_addr_inst_num =
      pco_ref_hwreg(PCO_SR_LOCAL_ADDR_INST_NUM, PCO_REG_CLASS_SPEC);

   pco_imadd64(&b,
               spill_inst_addr_comps[0],
               spill_inst_addr_comps[1],
               block_size,
               local_addr_inst_num,
               base_addr_lo,
               base_addr_hi,
               pco_ref_null());
}

/** Emits the address calculation for a spilled value. */
static void
spill_address(pco_builder *b, unsigned spill_offset, const pco_ra_ctx *ctx)
{
   pco_movi32(b, ctx->spill_offset, pco_ref_imm32(spill_offset));
   pco_imadd64(b,
               ctx->spill_addr_comps[0],
               ctx->spill_addr_comps[1],
               ctx->spill_offset,
               pco_4,
               ctx->spill_inst_addr_comps[0],
               ctx->spill_inst_addr_comps[1],
               pco_ref_null());
}

/** Returns a mask of the temps for loads that an instruction already reads. */
static unsigned spill_loads_used(pco_instr *instr, const pco_ra_ctx *ctx)
{
   unsigned used = 0;

   pco_foreach_instr_src (psrc, instr) {
      if (!pco_ref_is_temp(*psrc))
         continue;

      unsigned temp = pco_ref_get_temp(*psrc);
      if (temp >= ctx->spill_load_base &&
          temp < ctx->spill_load_base + ctx->spill_loads)
         used |= BITFIELD_BIT(temp - ctx->spill_load_base);
   }

   return used;
}

/**
 * \brief Finds the variables that can't be spilled (any more), as an
 *        instruction has no temp left for them.
 */
static void
spill_find_blocked(pco_func *func, const pco_ra_ctx *ctx, BITSET_WORD *blocked)
{
   pco_foreach_instr_in_func (instr, func) {
      bool block_dests = false;
      bool block_srcs = spill_loads_used(instr, ctx) ==
                        BITFIELD_MASK(ctx->spill_loads);

      pco_foreach_instr_dest (pdest, instr) {
         block_dests |= pco_ref_is_temp(*pdest) &&
                        pco_ref_get_temp(*pdest) ==
                           pco_ref_get_temp(ctx->spill_data);
      }

      /* Temps may be accessed until the fence, which has to come first. */
      pco_foreach_instr_src (psrc, instr) {
         if (!pco_ref_is_drc(*psrc) || instr->op == PCO_OP_WDF)
            continue;

         pco_instr *next_instr = pco_next_instr(instr);
         if (!next_instr || next_instr->op != PCO_OP_WDF)
            block_dests = block_srcs = true;
      }

      if (block_dests) {
         pco_foreach_instr_dest_ssa (pdest, instr) {
            BITSET_SET(blocked, pdest->val);
         }
      }

      if (block_srcs) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            BITSET_SET(blocked, psrc->val);
         }
      }
   }
}

static void spill(unsigned spill_index, pco_func *func, pco_ra_ctx *ctx)
{
   unsigned spill_offset = ctx->spilled_temps++;

   pco_foreach_instr_in_func_safe (instr, func) {
      pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
      pco_ref load = pco_ref_null();

      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val != spill_index)
            continue;

         if (pco_ref_is_null(load)) {
            unsigned free_loads = BITFIELD_MASK(ctx->spill_loads) &
                                  ~spill_loads_used(instr, ctx);
            assert(free_loads);

            load = pco_ref_hwreg(ctx->spill_load_base + ffs(free_loads) - 1,
                                 PCO_REG_CLASS_TEMP);

            spill_address(&b, spill_offset, ctx);
            pco_ld(&b,
                   load,
                   pco_ref_drc(PCO_DRC_0),
                   pco_ref_imm8(1),
                   ctx->spill_addr,
                   .mcu_cache_mode_ld = PCO_MCU_CACHE_MODE_LD_NORMAL);

            pco_wdf(&b, pco_ref_drc(PCO_DRC_0));
         }

         pco_ref src = load;
         pco_ref_xfer_mods(&src, psrc, false);
         *psrc = src;
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         if (pdest->val != spill_index)
            continue;

         pco_ref dest = ctx->spill_data;
         pco_ref_xfer_mods(&dest, pdest, false);
         *pdest = dest;

         pco_instr *next_instr = pco_next_instr(instr);
         if (next_instr && next_instr->op == PCO_OP_WDF)
            b.cursor = pco_cursor_after_instr(next_instr);
         else
            b.cursor = pco_cursor_after_instr(instr);

         /* Not before the instruction: the temps for the address are also used
          * to load its sources.
          */
         spill_address(&b, spill_offset, ctx);
         pco_st32(&b,
                  ctx->spill_data,
                  pco_ref_drc(PCO_DRC_0),
                  pco_ref_imm8(1),
                  ctx->spill_addr_data,
                  pco_ref_null(),
                  .mcu_cache_mode_st = PCO_MCU_CACHE_MODE_ST_WRITE_THROUGH);

         pco_wdf(&b, pco_ref_drc(PCO_DRC_0));

         break;
      }
   }
}

/** Returns the highest number of temps that are alive at once. */
static unsigned max_pressure(const struct live_range *live_ranges,
                             const unsigned *var_chans,
                             unsigned num_vars,
                             void *mem_ctx)
{
   unsigned num_points = 0;
   for (unsigned u = 0; u < num_vars; ++u) {
      if (live_ranges[u].start != ~0U)
         num_points = MAX2(num_points, live_ranges[u].end + 1);
   }

   int *changes = rzalloc_array(mem_ctx, int, num_points + 1);
   for (unsigned u = 0; u < num_vars; ++u) {
      if (live_ranges[u].start == ~0U ||
          live_ranges[u].start >= live_ranges[u].end)
         continue;

      changes[live_ranges[u].start] += var_chans[u];
      changes[live_ranges[u].end] -= var_chans[u];
   }

   int pressure = 0;
   int highest = 0;
   for (unsigned p = 0; p < num_points; ++p) {
      pressure += changes[p];
      highest = MAX2(highest, pressure);
   }

   return highest;
}

/** A variable to be placed in consecutive temps by the interval packer. */
struct pack_node {
   unsigned var;
   unsigned chans;
   unsigned start; /** Of its first live component. */
   struct live_range *comps;
};

/** A live range placed in a temp. */
struct pack_range {
   struct live_range range;
   unsigned node;
};

/** A component of a variable that an instruction accesses. */
struct pack_ref {
   unsigned var;
   unsigned offset;
};

/** The temps of an instruction and what it costs if their banks collide. */
struct pack_instr {
   struct pack_ref src[8];
   struct pack_ref dest[4];
   uint8_t num_srcs;
   uint8_t num_dests;
   uint8_t src_cost;
   uint8_t dest_cost;
};

/** Temps of an asynchronous write and what may still be accessing temps. */
struct pack_async {
   struct pack_ref dest;
   unsigned dest_chans;
   struct util_dynarray busy; /** struct pack_ref, with a size of 1. */
};

struct pack_ctx {
   unsigned num_nodes;
   struct pack_node *nodes;
   unsigned num_temps;
   unsigned *order; /** Indices of nodes in the order they're placed. */
   unsigned *regs; /** Per variable, ~0 if not placed. */
   struct util_dynarray *temps; /** Live ranges placed in each temp. */
   unsigned num_instrs;
   struct pack_instr *instrs;
   struct util_dynarray asyncs; /** struct pack_async */
};

#define PCO_RA_PACK_MAX_NODES 512
#define PCO_RA_PACK_TRIES 256
#define PCO_RA_PACK_MOVES 4096
#define PCO_RA_PACK_FENCE_COST 48

static inline bool ranges_overlap(struct live_range a, struct live_range b)
{
   return a.start < b.end && b.start < a.end;
}

static bool
pack_fits(struct pack_ctx *pack, struct pack_node *node, unsigned reg)
{
   for (unsigned c = 0; c < node->chans; ++c) {
      if (node->comps[c].start == ~0U)
         continue;

      util_dynarray_foreach (&pack->temps[reg + c], struct pack_range, range) {
         if (ranges_overlap(node->comps[c], range->range))
            return false;
      }
   }

   return true;
}

/** Number of instructions the temps would have been unused before a node. */
static unsigned
pack_gap(struct pack_ctx *pack, struct pack_node *node, unsigned reg)
{
   unsigned gap = 0;

   for (unsigned c = 0; c < node->chans; ++c) {
      if (node->comps[c].start == ~0U)
         continue;

      unsigned last = 0;
      util_dynarray_foreach (&pack->temps[reg + c], struct pack_range, range) {
         if (range->range.end <= node->comps[c].start)
            last = MAX2(last, range->range.end);
      }

      gap += node->comps[c].start - last;
   }

   return gap;
}

static void pack_place(struct pack_ctx *pack, unsigned n, unsigned reg)
{
   struct pack_node *node = &pack->nodes[n];

   pack->regs[node->var] = reg;
   for (unsigned c = 0; c < node->chans; ++c) {
      if (node->comps[c].start == ~0U)
         continue;

      struct pack_range range = { .range = node->comps[c], .node = n };
      util_dynarray_append(&pack->temps[reg + c], range);
   }
}

static void pack_remove(struct pack_ctx *pack, unsigned n)
{
   struct pack_node *node = &pack->nodes[n];
   unsigned reg = pack->regs[node->var];

   for (unsigned c = 0; c < node->chans; ++c) {
      util_dynarray_foreach (&pack->temps[reg + c], struct pack_range, range) {
         if (range->node == n) {
            *range = util_dynarray_pop(&pack->temps[reg + c], struct pack_range);
            break;
         }
      }
   }
}

static bool pack_try(struct pack_ctx *pack, unsigned attempt, uint32_t *seed)
{
   for (unsigned t = 0; t < pack->num_temps; ++t)
      util_dynarray_clear(&pack->temps[t]);

   for (unsigned n = 0; n < pack->num_nodes; ++n) {
      struct pack_node *node = &pack->nodes[pack->order[n]];
      unsigned best_reg = ~0U;
      unsigned best_cost = ~0U;

      for (unsigned reg = 0; reg + node->chans <= pack->num_temps; ++reg) {
         if (!pack_fits(pack, node, reg))
            continue;

         unsigned cost;
         if (attempt % 4 == 0) {
            cost = pack_gap(pack, node, reg);
         } else if (attempt % 4 == 1) {
            /* Vectors from the bottom, scalars from the top. */
            cost = node->chans > 1 ? reg : pack->num_temps - reg;
         } else {
            *seed = *seed * 1664525u + 1013904223u;
            cost = attempt % 4 == 2 ? *seed >> 16
                                    : pack_gap(pack, node, reg) * 4 +
                                         (*seed >> 29);
         }

         if (cost < best_cost) {
            best_cost = cost;
            best_reg = reg;
         }
      }

      if (best_reg == ~0U) {
         /* Place the one that didn't fit earlier the next time. */
         unsigned to = n / 2;
         unsigned failed = pack->order[n];
         memmove(&pack->order[to + 1],
                 &pack->order[to],
                 (n - to) * sizeof(*pack->order));
         pack->order[to] = failed;
         return false;
      }

      pack_place(pack, pack->order[n], best_reg);
   }

   return true;
}

/**
 * Temps are in 4 banks, in the order 0 1 2 3 3 2 1 0. Reading two temps of the
 * same bank, or writing two, takes another cycle.
 */
static inline unsigned temp_bank(unsigned temp)
{
   temp %= 8;
   return temp < 4 ? temp : 7 - temp;
}

static bool pack_refs_collide(struct pack_ctx *pack,
                              const struct pack_ref *refs,
                              unsigned num_refs)
{
   unsigned used = 0;
   unsigned temps[ARRAY_SIZE(((struct pack_instr *)0)->src)];

   for (unsigned u = 0; u < num_refs; ++u) {
      temps[u] = pack->regs[refs[u].var] + refs[u].offset;

      bool same = false;
      for (unsigned v = 0; v < u; ++v)
         same |= temps[v] == temps[u];
      if (same)
         continue;

      unsigned bit = 1U << temp_bank(temps[u]);
      if (used & bit)
         return true;
      used |= bit;
   }

   return false;
}

static unsigned pack_cost(struct pack_ctx *pack)
{
   unsigned cost = 0;

   for (unsigned i = 0; i < pack->num_instrs; ++i) {
      struct pack_instr *instr = &pack->instrs[i];

      if (instr->src_cost &&
          pack_refs_collide(pack, instr->src, instr->num_srcs))
         cost += instr->src_cost;
      if (instr->dest_cost &&
          pack_refs_collide(pack, instr->dest, instr->num_dests))
         cost += instr->dest_cost;
   }

   util_dynarray_foreach (&pack->asyncs, struct pack_async, async) {
      unsigned dest = pack->regs[async->dest.var] + async->dest.offset;

      util_dynarray_foreach (&async->busy, struct pack_ref, ref) {
         unsigned temp = pack->regs[ref->var] + ref->offset;
         if (temp >= dest && temp < dest + async->dest_chans) {
            cost += PCO_RA_PACK_FENCE_COST;
            break;
         }
      }
   }

   return cost;
}

/** Moves variables around so that fewer accesses collide. */
static void pack_improve(struct pack_ctx *pack, uint32_t *seed)
{
   unsigned cost = pack_cost(pack);
   unsigned best_cost = cost;
   unsigned *best = rzalloc_array_size(NULL, sizeof(*best), pack->num_nodes);

   for (unsigned n = 0; n < pack->num_nodes; ++n)
      best[n] = pack->regs[pack->nodes[n].var];

   unsigned moves =
      MIN2(PCO_RA_PACK_MOVES, 400000 / MAX2(pack->num_instrs, 1));
   for (unsigned m = 0; m < moves && best_cost; ++m) {
      *seed = *seed * 1664525u + 1013904223u;
      unsigned a = (*seed >> 8) % pack->num_nodes;
      *seed = *seed * 1664525u + 1013904223u;
      struct pack_node *node_a = &pack->nodes[a];
      if (node_a->chans > pack->num_temps)
         continue;
      unsigned old_a = pack->regs[node_a->var];
      unsigned b = ~0U;
      unsigned old_b = 0, new_a, new_b = 0;

      if (*seed >> 31) {
         new_a = (*seed >> 8) % (pack->num_temps - node_a->chans + 1);
      } else {
         /* Exchange two. */
         b = (*seed >> 8) % pack->num_nodes;
         if (b == a)
            continue;
         old_b = pack->regs[pack->nodes[b].var];
         new_a = old_b;
         new_b = old_a;
         if (new_a + node_a->chans > pack->num_temps ||
             new_b + pack->nodes[b].chans > pack->num_temps)
            continue;
      }

      if (new_a == old_a)
         continue;

      pack_remove(pack, a);
      if (b != ~0U)
         pack_remove(pack, b);

      bool fits = pack_fits(pack, node_a, new_a);
      if (fits) {
         pack_place(pack, a, new_a);
         if (b != ~0U) {
            fits = pack_fits(pack, &pack->nodes[b], new_b);
            if (fits)
               pack_place(pack, b, new_b);
            else
               pack_remove(pack, a);
         }
      }

      if (fits) {
         unsigned new_cost = pack_cost(pack);
         /* Accept slightly worse ones now and then in the first half. */
         bool explore = m < moves / 2 && ((*seed >> 3) & 15) == 0;
         if (new_cost <= cost || (explore && new_cost <= cost + 4)) {
            cost = new_cost;
            if (cost < best_cost) {
               best_cost = cost;
               for (unsigned n = 0; n < pack->num_nodes; ++n)
                  best[n] = pack->regs[pack->nodes[n].var];
            }
            continue;
         }

         pack_remove(pack, a);
         if (b != ~0U)
            pack_remove(pack, b);
      }

      pack_place(pack, a, old_a);
      if (b != ~0U)
         pack_place(pack, b, old_b);
   }

   for (unsigned n = 0; n < pack->num_nodes; ++n)
      pack->regs[pack->nodes[n].var] = best[n];

   ralloc_free(best);
}

static int cmp_pack_nodes(const void *_a, const void *_b)
{
   const struct pack_node *a = _a;
   const struct pack_node *b = _b;

   if (a->start != b->start)
      return a->start < b->start ? -1 : 1;
   if (a->chans != b->chans)
      return a->chans > b->chans ? -1 : 1;
   return a->var < b->var ? -1 : a->var > b->var;
}

static inline void
resolve_ref(pco_ref *ref, unsigned *offset, struct hash_table_u64 *overrides)
{
   struct vec_override *override =
      _mesa_hash_table_u64_search(overrides, ref->val);

   *offset = override ? override->offset : 0;
   if (override)
      *ref = override->ref;
}

/**
 * Interpolation writes temps asynchronously. It needs an expensive fence if
 * previous instructions could still be using them.
 */
static void pack_collect_asyncs(struct pack_ctx *pack,
                                pco_func *func,
                                struct hash_table_u64 *overrides,
                                void *mem_ctx)
{
   unsigned num_ssas = func->next_ssa;

   util_dynarray_init(&pack->asyncs, mem_ctx);

   pco_foreach_instr_in_func (instr, func) {
      if ((instr->op != PCO_OP_DITR && instr->op != PCO_OP_DITRP &&
           instr->op != PCO_OP_ITRSMPP) ||
          !pco_ref_is_ssa(instr->dest[0]))
         continue;

      pco_ref ref = instr->dest[0];
      struct pack_async async = {
         .dest_chans = pco_ref_get_chans(ref),
      };
      resolve_ref(&ref, &async.dest.offset, overrides);
      async.dest.var = ref.val;
      util_dynarray_init(&async.busy, mem_ctx);
      bool alu = false;

      pco_foreach_instr_in_func_from_rev (prev, instr) {
         /* Waits are going to be moved down to the first use of a result, so
          * expect a sample to be back when something else was calculated since.
          */
         if (prev->op == PCO_OP_FENCE ||
             ((prev->op == PCO_OP_SMP || prev->op == PCO_OP_ITRSMPP) && alu))
            break;

         if (prev->op == PCO_OP_COMP)
            continue;

         alu |= prev->op != PCO_OP_SMP && prev->op != PCO_OP_WDF &&
                prev->op != PCO_OP_DITR && prev->op != PCO_OP_DITRP &&
                prev->op != PCO_OP_ITRSMPP &&
                prev->op != PCO_OP_VEC;

         for (unsigned i = 0; i < prev->num_dests + prev->num_srcs; ++i) {
            ref = i < prev->num_dests ? prev->dest[i]
                                      : prev->src[i - prev->num_dests];
            unsigned chans = pco_ref_get_chans(ref);
            unsigned offset = 0;
            if (pco_ref_is_ssa(ref))
               resolve_ref(&ref, &offset, overrides);
            else if (pco_ref_is_vreg(ref))
               ref.val += num_ssas;
            else
               continue;

            for (unsigned c = 0; c < chans; ++c) {
               struct pack_ref busy = { .var = ref.val, .offset = offset + c };
               util_dynarray_append(&async.busy, busy);
            }
         }
      }

      util_dynarray_append(&pack->asyncs, async);
   }
}

/**
 * Collects the accesses that should not collide: the extra cycle only matters
 * when an instruction waits for a result of one of the previous few.
 */
static void pack_collect_instrs(struct pack_ctx *pack,
                                pco_func *func,
                                struct hash_table_u64 *overrides,
                                unsigned num_vars,
                                void *mem_ctx)
{
   static const uint8_t dist_cost[] = { 0, 8, 4, 3, 2 };
   unsigned num_ssas = func->next_ssa;
   unsigned *written = rzalloc_array_size(mem_ctx, sizeof(*written), num_vars);
   unsigned count = 0;

   pco_foreach_instr_in_func (instr, func) {
      ++count;
   }
   pack->instrs = rzalloc_array_size(mem_ctx, sizeof(*pack->instrs), count);

   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_VEC || instr->op == PCO_OP_COMP ||
          instr->op == PCO_OP_WDF)
         continue;

      unsigned pos = pack->num_instrs++;
      struct pack_instr *info = &pack->instrs[pos];
      bool async = false;

      pco_foreach_instr_src (psrc, instr) {
         async |= pco_ref_is_drc(*psrc);
      }

      pco_foreach_instr_src (psrc, instr) {
         pco_ref ref = *psrc;
         unsigned offset = 0;
         if (pco_ref_is_ssa(ref)) {
            unsigned def = written[ref.val];
            if (def && pos + 1 - def < ARRAY_SIZE(dist_cost)) {
               uint8_t cost = dist_cost[pos + 1 - def];
               struct pack_instr *writer = &pack->instrs[def - 1];
               writer->dest_cost = MAX2(writer->dest_cost, cost);
               info->src_cost = MAX2(info->src_cost, cost);
            }
            resolve_ref(&ref, &offset, overrides);
         } else if (pco_ref_is_vreg(ref)) {
            ref.val += num_ssas;
         } else {
            continue;
         }

         if (pco_ref_is_scalar(*psrc) &&
             info->num_srcs < ARRAY_SIZE(info->src)) {
            info->src[info->num_srcs++] =
               (struct pack_ref){ .var = ref.val, .offset = offset };
         }
      }

      if (async) {
         info->num_srcs = 0;
         continue;
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_ref ref = *pdest;
         unsigned offset = 0;
         written[ref.val] = pos + 1;
         resolve_ref(&ref, &offset, overrides);
         if (pco_ref_is_scalar(*pdest) &&
             info->num_dests < ARRAY_SIZE(info->dest)) {
            info->dest[info->num_dests++] =
               (struct pack_ref){ .var = ref.val, .offset = offset };
         }
      }
   }
}

/**
 * \brief Allocates temps by packing the live ranges of vector components.
 *
 * Graph coloring keeps all temps of a vector reserved until the last use of any
 * of its components. This tracks each component on its own, so that others can
 * use the temps of those that are dead already.
 *
 * \param[in,out] func PCO function.
 * \param[in] overrides Variables that are part of others.
 * \param[in] num_temps Number of temps available.
 * \param[in] mem_ctx Memory context for the result.
 * \return The first temp of each variable (vregs after SSA variables), or NULL.
 */
static unsigned *pack_temps(pco_func *func,
                            struct hash_table_u64 *overrides,
                            unsigned num_temps,
                            void *mem_ctx)
{
   unsigned num_ssas = func->next_ssa;
   unsigned num_vars = num_ssas + func->next_vreg;
   void *tmp_ctx = ralloc_context(NULL);
   unsigned *regs = NULL;

   struct live_range **ranges =
      rzalloc_array_size(tmp_ctx, sizeof(*ranges), num_vars);
   unsigned *chans = rzalloc_array_size(tmp_ctx, sizeof(*chans), num_vars);
   unsigned num_nodes = 0;

   /* Size of each variable. */
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest (pdest, instr) {
         pco_ref ref = *pdest;
         unsigned offset = 0;
         if (pco_ref_is_ssa(ref))
            resolve_ref(&ref, &offset, overrides);
         else if (pco_ref_is_vreg(ref))
            ref.val += num_ssas;
         else
            continue;

         unsigned num = MAX2(chans[ref.val], pco_ref_get_chans(ref));
         if (!ranges[ref.val])
            ++num_nodes;
         else if (num == chans[ref.val])
            continue;

         chans[ref.val] = num;
         ranges[ref.val] =
            ralloc_array_size(tmp_ctx, sizeof(**ranges), num);
         for (unsigned c = 0; c < num; ++c)
            ranges[ref.val][c] = (struct live_range){ .start = ~0U, .end = 0 };
      }
   }

   if (!num_nodes || num_nodes > PCO_RA_PACK_MAX_NODES)
      goto out;

   pco_foreach_instr_in_func (instr, func) {
      /* Results of asynchronous instructions arrive until the next wait. */
      unsigned dest_end = instr->index + 1;
      pco_foreach_instr_src (psrc, instr) {
         if (!pco_ref_is_drc(*psrc) || instr->op == PCO_OP_WDF)
            continue;

         pco_foreach_instr_in_func_from (wait, instr) {
            if (wait->op == PCO_OP_WDF) {
               dest_end = wait->index + 1;
               break;
            }
         }
         break;
      }

      if (instr->op != PCO_OP_COMP) {
         pco_foreach_instr_dest (pdest, instr) {
            pco_ref ref = *pdest;
            unsigned offset = 0;
            if (pco_ref_is_ssa(ref))
               resolve_ref(&ref, &offset, overrides);
            else if (pco_ref_is_vreg(ref))
               ref.val += num_ssas;
            else
               continue;

            for (unsigned c = 0; c < pco_ref_get_chans(*pdest); ++c) {
               if (offset + c >= chans[ref.val])
                  goto out;

               struct live_range *range = &ranges[ref.val][offset + c];
               range->start = MIN2(range->start, instr->index);
               range->end = MAX2(range->end, dest_end);
            }
         }

         /* Repeated instructions and copies into vectors write a part of their
          * destination before the last source is read.
          */
         bool early_write =
            instr->op == PCO_OP_VEC ||
            (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) > 1);

         pco_foreach_instr_src (psrc, instr) {
            pco_ref ref = *psrc;
            unsigned offset = 0;
            if (pco_ref_is_ssa(ref))
               resolve_ref(&ref, &offset, overrides);
            else if (pco_ref_is_vreg(ref))
               ref.val += num_ssas;
            else
               continue;

            for (unsigned c = 0; c < pco_ref_get_chans(*psrc); ++c) {
               if (offset + c >= chans[ref.val])
                  goto out;

               struct live_range *range = &ranges[ref.val][offset + c];
               range->end = MAX2(range->end, instr->index + early_write);
            }
         }
      }
   }

   /* Same as for whole variables: keep them for all iterations of a loop. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));
      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));
      unsigned loop_start = pco_first_instr(prologue_block)->index;
      unsigned loop_end = pco_last_instr(epilogue_block)->index;

      for (unsigned var = 0; var < num_vars; ++var) {
         for (unsigned c = 0; c < chans[var]; ++c) {
            struct live_range *range = &ranges[var][c];
            if (range->start < loop_start && range->end > loop_start &&
                range->end < loop_end)
               range->end = loop_end;
         }
      }
   }

   struct pack_ctx pack = {
      .num_temps = num_temps,
      .nodes = rzalloc_array_size(tmp_ctx, sizeof(*pack.nodes), num_nodes),
      .order = rzalloc_array_size(tmp_ctx, sizeof(*pack.order), num_nodes),
      .regs = rzalloc_array_size(mem_ctx, sizeof(*pack.regs), num_vars),
      .temps = rzalloc_array_size(tmp_ctx, sizeof(*pack.temps), num_temps),
   };

   for (unsigned t = 0; t < num_temps; ++t)
      util_dynarray_init(&pack.temps[t], tmp_ctx);

   for (unsigned var = 0; var < num_vars; ++var) {
      if (!chans[var])
         continue;

      struct pack_node *node = &pack.nodes[pack.num_nodes++];
      node->var = var;
      node->chans = chans[var];
      node->comps = ranges[var];
      node->start = ~0U;
      for (unsigned c = 0; c < node->chans; ++c)
         node->start = MIN2(node->start, node->comps[c].start);
   }

   qsort(pack.nodes, pack.num_nodes, sizeof(*pack.nodes), cmp_pack_nodes);
   for (unsigned n = 0; n < pack.num_nodes; ++n)
      pack.order[n] = n;

   uint32_t seed = 1;
   for (unsigned attempt = 0; attempt < PCO_RA_PACK_TRIES; ++attempt) {
      if (pack_try(&pack, attempt, &seed)) {
         pack_collect_instrs(&pack, func, overrides, num_vars, tmp_ctx);
         pack_collect_asyncs(&pack, func, overrides, tmp_ctx);
         pack_improve(&pack, &seed);
         regs = pack.regs;
         break;
      }
   }

out:
   ralloc_free(tmp_ctx);
   return regs;
}

/**
 * \brief Performs register allocation on a function.
 *
 * \param[in,out] func PCO shader.
 * \param[in,out] ctx Register allocation context.
 * \return True if registers were allocated.
 */
static bool pco_ra_func(pco_func *func, pco_ra_ctx *ctx)
{
   /* TODO: support multiple functions and calls. */
   assert(func->type == PCO_FUNC_TYPE_ENTRYPOINT);

   /* TODO: loop lifetime extension.
    * TODO: track successors/predecessors.
    */

   unsigned num_rsvd_vtxins = func->parent_shader->data.common.vtxins;
   unsigned num_ssas = func->next_ssa;
   unsigned num_vregs = func->next_vreg;
   unsigned num_vars = num_ssas + num_vregs + num_rsvd_vtxins;

   /* Collect used bit sizes. */
   uint8_t used_bits = 0;
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         used_bits |= (1 << pdest->bits);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      used_bits |= (1 << PCO_BITS_32);
   }

   /* No registers to allocate. */
   if (!used_bits) {
      ctx->state = PCO_RA_CTX_STATE_DONE;
      return false;
   }

   /* 64-bit vars should've been lowered by now. */
   assert(!(used_bits & (1 << PCO_BITS_64)));

   /* TODO: support multiple bit sizes. */
   bool only_32bit = used_bits == (1 << PCO_BITS_32);
   assert(only_32bit);

   struct ra_regs *ra_regs =
      ra_alloc_reg_set(func,
                       ctx->allocable_temps + ctx->allocable_vtxins,
                       !only_32bit);

   BITSET_WORD *comps =
      rzalloc_array_size(ra_regs, sizeof(*comps), BITSET_WORDS(num_ssas));

   BITSET_WORD *slices = find_slices(func, ra_regs);

   /* Overrides for vector coalescing. */
   struct hash_table_u64 *overrides = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func_rev (instr, func) {
      if (instr->op != PCO_OP_VEC ||
          BITSET_TEST(slices, instr->dest[0].val))
         continue;

      /* Can't override vec ssa sources if they're referenced more than once. */
      if (vec_has_repeated_ssas(instr))
         continue;

      pco_ref dest = instr->dest[0];
      unsigned offset = 0;

      struct vec_override *src_override =
         _mesa_hash_table_u64_search(overrides, dest.val);

      if (src_override) {
         dest = src_override->ref;
         offset += src_override->offset;
      }

      pco_foreach_instr_src (psrc, instr) {
         /* TODO: skip if vector producer is used by multiple things in a way
          * that doesn't allow coalescing. */
         /* TODO: can NIR scalarise things so that the only remaining vectors
          * can be used in this way? */

         if (pco_ref_is_ssa(*psrc)) {
            /* Make sure this hasn't already been overridden somewhere else! */
#if 1
            if (_mesa_hash_table_u64_search(overrides, psrc->val)) {
               BITSET_SET(comps, psrc->val);
               continue;
            }
#else
            assert(!_mesa_hash_table_u64_search(overrides, psrc->val));
#endif

            struct vec_override *src_override =
               rzalloc_size(overrides, sizeof(*src_override));
            src_override->ref = dest;
            src_override->offset = offset;

            _mesa_hash_table_u64_insert(overrides, psrc->val, src_override);
         }

         offset += pco_ref_get_chans(*psrc);
      }
   }

   /* Overrides for vector component uses. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_VEC &&
          BITSET_TEST(slices, instr->dest[0].val)) {
         /* The components have already been resolved to the other vector. */
         _mesa_hash_table_u64_insert(
            overrides,
            instr->dest[0].val,
            _mesa_hash_table_u64_search(overrides, instr->src[0].val));
         continue;
      }

      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src = instr->src[0];
      unsigned offset = pco_ref_get_imm(instr->src[1]);

      BITSET_SET(comps, dest.val);

      assert(pco_ref_is_ssa(src));
      assert(pco_ref_is_ssa(dest));

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src.val);

      if (vec_override) {
         src = vec_override->ref;
         offset += vec_override->offset;
      }

      struct vec_override *src_override =
         rzalloc_size(overrides, sizeof(*src_override));
      src_override->ref = src;
      src_override->offset = offset;
      _mesa_hash_table_u64_insert(overrides, dest.val, src_override);
   }

   /* Allocate classes. */
   struct hash_table_u64 *ra_classes = _mesa_hash_table_u64_create(ra_regs);
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         unsigned chans = pco_ref_get_chans(*pdest);
         /* TODO: bitset instead of search? */
         if (_mesa_hash_table_u64_search(ra_classes, chans))
            continue;

         /* Skip if collated. */
         if (_mesa_hash_table_u64_search(overrides, pdest->val))
            continue;

         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, chans);
         _mesa_hash_table_u64_insert(ra_classes, chans, ra_class);
      }
   }

   /* vregs are always 32x1. */
   if (num_vregs > 0) {
      if (!_mesa_hash_table_u64_search(ra_classes, 1)) {
         struct ra_class *ra_class = ra_alloc_contig_reg_class(ra_regs, 1);
         _mesa_hash_table_u64_insert(ra_classes, 1, ra_class);
      }
   }

   /* Assign registers to classes. */
   hash_table_u64_foreach (ra_classes, entry) {
      const unsigned stride = entry.key;
      struct ra_class *ra_class = entry.data;

      for (unsigned t = 0; t < ctx->allocable_temps - (stride - 1); ++t)
         ra_class_add_reg(ra_class, t);

      for (unsigned t = ctx->allocable_temps;
           t < ctx->allocable_temps + ctx->allocable_vtxins - (stride - 1);
           ++t)
         ra_class_add_reg(ra_class, t);
   }

   ra_set_finalize(ra_regs, NULL);

   struct ra_graph *ra_graph = ra_alloc_interference_graph(ra_regs, num_vars);
   ralloc_steal(ra_regs, ra_graph);

   /* Allocate and calculate live ranges. */
   struct live_range *live_ranges =
      rzalloc_array_size(ra_regs, sizeof(*live_ranges), num_vars);

   /* 0 for variables that are a part of another one. */
   unsigned *var_chans =
      rzalloc_array_size(ra_regs, sizeof(*var_chans), num_vars);

   for (unsigned u = 0; u < num_vars; ++u)
      live_ranges[u].start = ~0U;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_ref dest = *pdest;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, dest.val);

         if (override)
            dest = override->ref;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         if (override)
            continue;

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         ra_set_node_class(ra_graph, dest.val, ra_class);
         var_chans[dest.val] = chans;
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         pco_ref src = *psrc;
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, src.val);

         if (override)
            src = override->ref;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         pco_ref dest = *pdest;

         /* Place vregs after ssa vars. */
         dest.val += num_ssas;

         live_ranges[dest.val].start =
            MIN2(live_ranges[dest.val].start, instr->index);

         /* Set class if it hasn't already been set up in an override. */
         unsigned chans = pco_ref_get_chans(dest);
         struct ra_class *ra_class =
            _mesa_hash_table_u64_search(ra_classes, chans);
         assert(ra_class);

         ra_set_node_class(ra_graph, dest.val, ra_class);
         var_chans[dest.val] = chans;
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         pco_ref src = *psrc;

         /* Place vregs after ssa vars. */
         src.val += num_ssas;

         live_ranges[src.val].end =
            MAX2(live_ranges[src.val].end, instr->index);
      }

      /* Ensure that vertex input registers with pre-initialised data are not
       * clobbered too early.
       */
      if (ctx->allocable_vtxins > 0) {
         pco_foreach_instr_src_vtxin_reg (psrc, instr) {
            pco_ref src = *psrc;
            unsigned chans = pco_ref_get_chans(src);
            /* Place vtxin regs after ssa vars and vregs. */
            src.val += num_ssas + num_vregs;

            for (unsigned chan = 0; chan < chans; chan++) {
               live_ranges[src.val + chan].end =
                  MAX2(live_ranges[src.val + chan].end, instr->index);
               live_ranges[src.val + chan].start = 0;

               ra_set_node_reg(ra_graph,
                               src.val + chan,
                               psrc->val + chan + ctx->allocable_temps);
            }
         }
      }
   }

   /* Extend lifetimes of non-overriden vecs that have comp instructions. */
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op != PCO_OP_COMP)
         continue;

      pco_ref dest = instr->dest[0];
      pco_ref src_vec = instr->src[0];

      struct vec_override *vec_override =
         _mesa_hash_table_u64_search(overrides, src_vec.val);

      /* Already taken care of. */
      if (vec_override) {
         assert(live_ranges[src_vec.val].start == ~0U &&
                live_ranges[src_vec.val].end == 0);
         continue;
      }

      pco_extend_live_range(src_vec, dest, instr, overrides, live_ranges);
   }

   /* Extend lifetimes of vars in loops. */
   pco_foreach_loop_in_func (loop, func) {
      pco_block *prologue_block =
         pco_cf_node_as_block(pco_cf_node_head(&loop->prologue));

      pco_block *epilogue_block =
         pco_cf_node_as_block(pco_cf_node_tail(&loop->epilogue));

      unsigned loop_start_index = pco_first_instr(prologue_block)->index;
      unsigned loop_end_index = pco_last_instr(epilogue_block)->index;

      /* If a var is defined before a loop and stops being used during it,
       * extend its lifetime to the end of the loop.
       */

      for (unsigned var = 0; var < num_vars; ++var) {
         if (live_ranges[var].start < loop_start_index &&
             live_ranges[var].end > loop_start_index &&
             live_ranges[var].end < loop_end_index) {
            live_ranges[var].end = loop_end_index;
         }
      }
   }

   /* If there are instructions left with any unused dests that aren't/couldn't
    * be DCEd (e.g. because of side effects), ensure their range ends are setup
    * to avoid missing overlaps and clobbering regs.
    */
   for (unsigned var = 0; var < num_vars; ++var)
      if (live_ranges[var].start != ~0U && live_ranges[var].end == 0)
         live_ranges[var].end = live_ranges[var].start;

   /* Build interference graph from overlapping live ranges. */
   for (unsigned var0 = 0; var0 < num_vars; ++var0) {
      for (unsigned var1 = var0 + 1; var1 < num_vars; ++var1) {
         /* If the live ranges overlap, the register nodes interfere. */
         if ((live_ranges[var0].start != ~0U && live_ranges[var1].end != ~0U) &&
             !(live_ranges[var0].start >= live_ranges[var1].end ||
               live_ranges[var1].start >= live_ranges[var0].end)) {
            ra_add_node_interference(ra_graph, var0, var1);
         }
      }
   }

   pco_foreach_instr_in_func_rev (vec, func) {
      if (vec->op != PCO_OP_VEC || BITSET_TEST(slices, vec->dest[0].val))
         continue;

      pco_foreach_instr_src_ssa (psrc, vec) {
         ra_add_node_interference(ra_graph, vec->dest[0].val, psrc->val);
      }
   }

   /* Make srcs and dests interfere for instructions with repeat > 1. */
   pco_foreach_instr_in_func_rev (instr, func) {
      if (!pco_instr_has_rpt(instr))
         continue;

      if (pco_instr_get_rpt(instr) < 2)
         continue;

      pco_foreach_instr_dest_ssa (pdest, instr) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            ra_add_node_interference(ra_graph, pdest->val, psrc->val);
         }
      }
   }

   bool allocated = false;
   unsigned *packed = NULL;
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL &&
       !ctx->allocable_vtxins && !ctx->temp_alloc_offset) {
      packed = pack_temps(func, overrides, ctx->allocable_temps, ra_regs);
      allocated = packed != NULL;
   }

   if (!allocated)
      allocated = ra_allocate(ra_graph);

#define NODE_REG(var) (packed ? packed[var] : ra_get_node_reg(ra_graph, var))
   bool force_spill = PCO_DEBUG(RA_FORCE_SPILL);
   if (ctx->state == PCO_RA_CTX_STATE_OPTIMAL && !allocated && !force_spill) {
      ralloc_free(ra_regs);
      return false;
   }
   if (!allocated || force_spill) {
      if (ctx->state < PCO_RA_CTX_STATE_SPILLING && !ctx->temp_alloc_offset) {
         ctx->spill_inst_addr_comps[0] = pco_ref_hwreg(0, PCO_REG_CLASS_TEMP);
         ctx->spill_inst_addr_comps[1] = pco_ref_hwreg(1, PCO_REG_CLASS_TEMP);

         ctx->spill_addr_comps[0] = pco_ref_hwreg(2, PCO_REG_CLASS_TEMP);
         ctx->spill_addr_comps[1] = pco_ref_hwreg(3, PCO_REG_CLASS_TEMP);

         ctx->spill_data = pco_ref_hwreg(4, PCO_REG_CLASS_TEMP);

         ctx->spill_offset = pco_ref_hwreg(5, PCO_REG_CLASS_TEMP);

         ctx->spill_addr = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 2);
         ctx->spill_addr_data = pco_ref_hwreg_vec(2, PCO_REG_CLASS_TEMP, 3);

         ctx->spill_load_base = PCO_RA_SPILL_FIXED_TEMPS;
         ctx->spill_loads =
            CLAMP(ctx->allocable_temps / 8, 1, PCO_RA_SPILL_MAX_LOADS);

         ctx->temp_alloc_offset = ctx->spill_load_base + ctx->spill_loads;
         assert(ctx->allocable_temps > ctx->temp_alloc_offset);
         ctx->allocable_temps -= ctx->temp_alloc_offset;

         setup_spill_base(func->parent_shader, ctx->spill_inst_addr_comps);
         ctx->state = PCO_RA_CTX_STATE_SPILLING;
      }

      unsigned *uses = rzalloc_array_size(ra_regs, sizeof(*uses), num_ssas);
      pco_foreach_instr_in_func (instr, func) {
         pco_foreach_instr_src_ssa (psrc, instr) {
            if (pco_ref_get_chans(*psrc) > 1)
               continue;

            ++uses[psrc->val];
         }
      }

      /* At least as many values have to be spilled as there are too many alive
       * at once, so do that without allocating again after each of them.
       */
      unsigned num_spills =
         max_pressure(live_ranges, var_chans, num_vars, ra_regs);
      num_spills = num_spills > ctx->allocable_temps
                      ? num_spills - ctx->allocable_temps
                      : 1;

      BITSET_WORD *blocked = BITSET_RZALLOC(ra_regs, num_ssas);
      for (unsigned n = 0; n < num_spills; ++n) {
         spill_find_blocked(func, ctx, blocked);

         for (unsigned u = 0; u < num_ssas; ++u) {
            ra_set_node_spill_cost(ra_graph,
                                   u,
                                   BITSET_TEST(blocked, u) ? 0.0f
                                                           : (float)uses[u]);
         }

         unsigned spill_index = ra_get_best_spill_node(ra_graph);
         if (spill_index == ~0) {
            if (n > 0)
               break;

            fprintf(stderr, "FATAL: Failed to get best spill node.\n");
            abort();
         }

         spill(spill_index, func, ctx);
         BITSET_SET(blocked, spill_index);
      }

      pco_index(func->parent_shader, false);

      ralloc_free(ra_regs);
      return false;
   }

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf("RA live ranges:\n");
      for (unsigned u = 0; u < num_vars; ++u)
         printf("  %c%u: %u, %u\n",
                u >= num_ssas ? '$' : '%',
                u >= num_ssas ? u - num_ssas : u,
                live_ranges[u].start,
                live_ranges[u].end);

      if (_mesa_hash_table_u64_num_entries(overrides)) {
         printf("RA overrides:\n");
         hash_table_u64_foreach (overrides, entry) {
            struct vec_override *override = entry.data;
            printf("  %%%" PRIu64 ": ref = ", entry.key);
            pco_print_ref(func->parent_shader, override->ref);
            printf(", offset = %u\n", override->offset);
         }
         printf("\n");
      }
   }

   /* Replace vars with allocated registers. */
   unsigned temps = 0;
   unsigned vtxins = 0;
   unsigned interns = 0;
   pco_foreach_instr_in_func_safe (instr, func) {
#if 1
      if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA))
         pco_print_shader(func->parent_shader, stdout, "ra debug");
#endif

      if (instr->op == PCO_OP_VEC &&
          BITSET_TEST(slices, instr->dest[0].val)) {
         pco_instr_delete(instr);
         continue;
      }

      /* Insert movs for scalar components of super vecs. */
      if (instr->op == PCO_OP_VEC) {
         pco_builder b =
            pco_builder_create(func, pco_cursor_before_instr(instr));

         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, instr->dest[0].val);

         unsigned offset = override ? override->offset : 0;

         unsigned temp_dest_base =
            override ? NODE_REG(override->ref.val)
                     : NODE_REG(instr->dest[0].val);

         struct util_dynarray copies = UTIL_DYNARRAY_INIT;

         unsigned highest_temp = 0;
         unsigned lowest_temp = ~0;

         enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);
         pco_foreach_instr_src (psrc, instr) {
            if (!pco_ref_is_ssa(*psrc) ||
                !_mesa_hash_table_u64_search(overrides, psrc->val) ||
                BITSET_TEST(comps, psrc->val)) {
               unsigned chans = pco_ref_get_chans(*psrc);

               unsigned temp_src_base = ~0U;
               if (pco_ref_is_ssa(*psrc)) {
                  temp_src_base = NODE_REG(psrc->val);

                  struct vec_override *src_override =
                     _mesa_hash_table_u64_search(overrides, psrc->val);
                  if (src_override) {
                     temp_src_base =
                        NODE_REG(src_override->ref.val);
                     temp_src_base += src_override->offset;
                  }
               } else if (pco_ref_is_vreg(*psrc)) {
                  temp_src_base =
                     NODE_REG(psrc->val + num_ssas);
               }

               for (unsigned u = 0; u < chans; ++u) {
                  pco_ref dest;
                  if (temp_dest_base + offset >= ctx->allocable_temps) {
                     dest = pco_ref_hwreg(temp_dest_base + offset -
                                             ctx->allocable_temps,
                                          PCO_REG_CLASS_VTXIN);
                  } else {
                     dest = pco_ref_hwreg(temp_dest_base + offset,
                                          PCO_REG_CLASS_TEMP);
                     dest = pco_ref_offset(dest, ctx->temp_alloc_offset);
                  }

                  dest = pco_ref_offset(dest, u);

                  pco_ref src;
                  if (pco_ref_is_ssa(*psrc) || pco_ref_is_vreg(*psrc)) {
                     if (temp_src_base >= ctx->allocable_temps) {
                        src =
                           pco_ref_hwreg(temp_src_base - ctx->allocable_temps,
                                         PCO_REG_CLASS_VTXIN);
                     } else {
                        src = pco_ref_hwreg(temp_src_base, PCO_REG_CLASS_TEMP);
                        src = pco_ref_offset(src, ctx->temp_alloc_offset);
                     }
                  } else {
                     src = pco_ref_chans(*psrc, 1);
                  }

                  src = pco_ref_offset(src, u);

                  pco_ref_xfer_mods(&src, psrc, false);

                  /* if (!pco_refs_are_equal(src, dest, true)) */ {
                     highest_temp =
                        MAX3(highest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : highest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : highest_temp);

                     lowest_temp =
                        MIN3(lowest_temp,
                             pco_ref_is_temp(src) ? pco_ref_get_temp(src)
                                                  : lowest_temp,
                             pco_ref_is_temp(dest) ? pco_ref_get_temp(dest)
                                                   : lowest_temp);
                     pco_copy copy = {
                        .src = src,
                        .dest = dest,
                        .s1 = pco_ref_is_reg(src) &&
                              pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC,
                     };

                     /*
                     if (pco_ref_is_reg(src) &&
                         pco_ref_get_reg_class(src) == PCO_REG_CLASS_SPEC) {
                        pco_movs1(&b, dest, src, .exec_cnd = exec_cnd);
                     } else {
                        pco_mbyp(&b, dest, src, .exec_cnd = exec_cnd);
                     }
                     */

                     util_dynarray_append(&copies, copy);
                  }
               }

               temps = MAX2(temps,
                            temp_dest_base + offset + chans +
                               ctx->temp_alloc_offset);
            }

            offset += pco_ref_get_chans(*psrc);
         }

         /* Emit copies. */
         emit_copies(&b, &copies, exec_cnd, highest_temp, lowest_temp);

         util_dynarray_fini(&copies);

         pco_instr_delete(instr);
         continue;
      } else if (instr->op == PCO_OP_COMP) {
         pco_instr_delete(instr);
         continue;
      }

      pco_foreach_instr_dest_ssa (pdest, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, pdest->val);

         unsigned val = NODE_REG(pdest->val);
         unsigned dest_temps = val + pco_ref_get_chans(*pdest);
         if (override) {
            val = NODE_REG(override->ref.val);
            dest_temps = val + pco_ref_get_chans(override->ref);
            val += override->offset;
         }

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_ssa (psrc, instr) {
         struct vec_override *override =
            _mesa_hash_table_u64_search(overrides, psrc->val);

         unsigned val =
            override
               ? NODE_REG(override->ref.val) + override->offset
               : NODE_REG(psrc->val);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      pco_foreach_instr_dest_vreg (pdest, instr) {
         unsigned val = NODE_REG(pdest->val + num_ssas);
         unsigned dest_temps = val + 1;

         pdest->type = PCO_REF_TYPE_REG;
         pdest->reg_class = PCO_REG_CLASS_TEMP;
         pdest->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            pdest->reg_class = PCO_REG_CLASS_VTXIN;
            pdest->val = val - ctx->allocable_temps;
            vtxins = MAX2(vtxins, dest_temps - ctx->allocable_temps);
         } else {
            temps = MAX2(temps, dest_temps + ctx->temp_alloc_offset);
         }
      }

      pco_foreach_instr_src_vreg (psrc, instr) {
         unsigned val = NODE_REG(psrc->val + num_ssas);

         psrc->type = PCO_REF_TYPE_REG;
         psrc->reg_class = PCO_REG_CLASS_TEMP;
         psrc->val = val + ctx->temp_alloc_offset;

         /* Got a vertex input register. */
         if (val >= ctx->allocable_temps) {
            psrc->reg_class = PCO_REG_CLASS_VTXIN;
            psrc->val = val - ctx->allocable_temps;
         }
      }

      /* Drop no-ops. */
      if (instr->op == PCO_OP_MBYP &&
          (pco_ref_is_ssa(instr->src[0]) || pco_ref_is_vreg(instr->src[0])) &&
          pco_refs_are_equal(instr->src[0], instr->dest[0], true)) {
         pco_instr_delete(instr);
      }
   }

   ralloc_free(ra_regs);

   func->temps = temps;
   func->vtxins = vtxins;

   if (pco_should_print_shader(func->parent_shader) && PCO_DEBUG_PRINT(RA)) {
      printf(
         "RA allocated %u (%s) temps, %u vtxins, %u interns from %u SSA vars, %u vregs.\n",
         temps,
         (ctx->state == PCO_RA_CTX_STATE_OPTIMAL ? "opt" : "max"),
         vtxins,
         interns,
         num_ssas,
         num_vregs);
   }

#undef NODE_REG

   ctx->state = PCO_RA_CTX_STATE_DONE;
   return true;
}

/* Measured on GE8300: shaders that sample textures get slower with the 9th,
 * 17th and 25th temp. Others run at the same speed with 16 to 48.
 */
#define PCO_RA_TEMP_BLOCK_SIZE 8U
#define PCO_RA_TEMPS_NO_WAITS 48U
/* The 9th temp makes hardly any difference, but fences do. */
#define PCO_RA_TEMPS_ITERATIONS 16U

/** Whether instances have to wait for textures or memory. */
static bool pco_ra_has_waits(pco_func *func)
{
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_WDF || instr->op == PCO_OP_DITRP ||
          instr->op == PCO_OP_DITR)
         continue;

      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_drc(*psrc))
            return true;
      }
   }

   return false;
}

/** Whether temps are written by iterations, which may need fences. */
static bool pco_ra_has_iterations(pco_func *func)
{
   pco_foreach_instr_in_func (instr, func) {
      if (instr->op == PCO_OP_DITR || instr->op == PCO_OP_DITRP ||
          instr->op == PCO_OP_ITRSMPP)
         return true;
   }

   return false;
}

/** Returns the size of the widest value, which has to fit in the temps. */
static unsigned pco_ra_max_chans(pco_func *func)
{
   unsigned max_chans = 0;

   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest_ssa (pdest, instr) {
         max_chans = MAX2(max_chans, pco_ref_get_chans(*pdest));
      }
   }

   return max_chans;
}

/**
 * \brief Register allocation pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_ra(pco_shader *shader)
{
   assert(!shader->is_grouped);

   /* Instruction indices need to be ordered for live ranges. */
   pco_index(shader, false);

   unsigned max_temps = rogue_get_temps(shader->ctx->dev_info);
   unsigned opt_temps = rogue_get_optimal_temps(shader->ctx->dev_info);
   bool alloc_max = PCO_DEBUG(RA_SKIP_OPT);

   /* If any vertex input registers are already used, round up to the nearest
    * multiple of 4 as vertex input registers are allocated in blocks of 4.
    *
    * This number is used by default as the maximum safe number of vertex input
    * registers that can be used is not currently known.
    */
   unsigned hw_vtxins = ALIGN_POT(shader->data.common.vtxins,
                                  ROGUE_USRM_GRANULARITY_IN_REGISTERS);

   if (shader->stage != MESA_SHADER_FRAGMENT && !shader->is_internal) {
      if (PCO_DEBUG(ALLOC_EXTRA_VTXINS)) {
         hw_vtxins = MAX2(hw_vtxins, rogue_get_vtxins());
      }
   }

   /* FIXME: Temporarily disable vtxin allocation due to vec handling bug. */
   hw_vtxins = 0;

   /* TODO: different number of temps available if preamble/phase change. */
   /* TODO: different number of temps available if barriers are in use. */
   /* TODO: support for internal registers. */
   pco_ra_ctx ctx = {
      .allocable_vtxins = hw_vtxins,
      .allocable_interns = 0,
   };

   if (shader->stage == MESA_SHADER_COMPUTE) {
      unsigned wg_size = shader->data.cs.workgroup_size[0] *
                         shader->data.cs.workgroup_size[1] *
                         shader->data.cs.workgroup_size[2];
      max_temps = rogue_max_wg_temps(shader->ctx->dev_info,
                                     max_temps,
                                     wg_size,
                                     shader->data.common.uses.barriers);
      if (max_temps <= opt_temps)
         alloc_max |= true;
   }

   /* Perform register allocation for each function. */
   bool progress = false;
   pco_foreach_func_in_shader (func, shader) {
      ctx.state = PCO_RA_CTX_STATE_OPTIMAL;
      ctx.allocable_temps = opt_temps;
      if (alloc_max) {
         ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         ctx.allocable_temps = max_temps;
      }
      progress |= preproc_vecs(func);

      /* Temps are reserved in blocks, and fewer of them allow for more
       * instances in flight, so try with as few blocks as possible.
       */
      if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL && !PCO_DEBUG(RA_FORCE_SPILL)) {
         unsigned min_temps = pco_ra_max_chans(func);
         if (shader->stage == MESA_SHADER_FRAGMENT && !pco_ra_has_waits(func))
            min_temps = MAX2(min_temps, PCO_RA_TEMPS_NO_WAITS);
         else if (pco_ra_has_iterations(func))
            min_temps = MAX2(min_temps, PCO_RA_TEMPS_ITERATIONS);

         for (unsigned temps = MAX2(min_temps, 1);
              temps < opt_temps && ctx.state == PCO_RA_CTX_STATE_OPTIMAL;
              ++temps) {
            temps = ALIGN_POT(temps, PCO_RA_TEMP_BLOCK_SIZE);
            if (temps >= opt_temps)
               break;

            ctx.allocable_temps = temps;
            progress |= pco_ra_func(func, &ctx);
         }

         if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL) {
            /* More of them make it easier to avoid bank collisions. */
            ctx.allocable_temps = MAX2(opt_temps, MIN2(min_temps, max_temps));
         }
      }

      while (ctx.state != PCO_RA_CTX_STATE_DONE) {
         progress |= pco_ra_func(func, &ctx);
         if (ctx.state == PCO_RA_CTX_STATE_OPTIMAL) {
            /* Fallback to maximum temp allocation in case optimal allocation
             * fails
             */
            ctx.allocable_temps = max_temps;
            ctx.state = PCO_RA_CTX_STATE_MAXIMUM;
         }
      }
      shader->data.common.temps = MAX2(shader->data.common.temps, func->temps);
      shader->data.common.vtxins =
         MAX2(shader->data.common.vtxins, func->vtxins);
   }

   shader->data.common.spilled_temps = ctx.spilled_temps;
   return progress;
}
