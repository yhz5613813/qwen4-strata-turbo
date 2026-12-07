import ctypes
from pathlib import Path

ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)

p = Path("/data/yihongzhu/qwen4_bench_20261207/strata-src/engine/src/kernels/cuda/iq_kernels.cu")
s = p.read_text()

# 1. Allow TD == 20, 23 in native_down_lds_kernel static_assert and add 4-row single-pass for NT == 512 && LDS_RB == 64
old_down_loop = """        for (int p = 0; p < LDS_RB / (2 * kWarps); ++p) {
            const int r0 = blockIdx.x * LDS_RB + p * (2 * kWarps) + warp, r1 = r0 + kWarps;
            if (r0 >= nrow) break;
            const bool two = r1 < nrow;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    if constexpr (kSplit<TD>) {
                        const auto rw0 = Split<TD>::template load<kStageSplit>(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TD>::template load<kStageSplit>(w1, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            const float a = F::dot(w0, xk, kbx, iqs);
                            const float b = F::dot(w1, xk, kbx, iqs);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]) * sd, b = warp_sum(s1[j]) * sd;
                    if (lane == 0) {
                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r0] = a;
                        if (two) out[(size_t) ent_dst[c0 + j] * L.n_embd + r1] = b;
                    }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }"""

new_down_loop = """        if constexpr (NT == 512 && kSplit<TD> && LDS_RB == 64) {
            const int r0 = blockIdx.x * LDS_RB + warp, r1 = r0 + 16, r2 = r0 + 32, r3 = r0 + 48;
            if (r3 < nrow) {
                const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
                const uint8_t* w1 = blob + L.down_off + (size_t) r1 * L.d_row;
                const uint8_t* w2 = blob + L.down_off + (size_t) r2 * L.d_row;
                const uint8_t* w3 = blob + L.down_off + (size_t) r3 * L.d_row;
                auto pass4 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC], s2[NTC], s3[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; s2[j] = 0.0f; s3[j] = 0.0f; }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const auto rw0 = Split<TD>::template load<kStageSplit>(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TD>::template load<kStageSplit>(w1, kbx, iqs, sgrid);
                        const auto rw2 = Split<TD>::template load<kStageSplit>(w2, kbx, iqs, sgrid);
                        const auto rw3 = Split<TD>::template load<kStageSplit>(w3, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                            s2[j] += Split<TD>::apply(rw2, xk, iqs);
                            s3[j] += Split<TD>::apply(rw3, xk, iqs);
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a0 = warp_sum(s0[j]) * sd, a1 = warp_sum(s1[j]) * sd;
                        const float a2 = warp_sum(s2[j]) * sd, a3 = warp_sum(s3[j]) * sd;
                        if (lane == 0) {
                            float* dst = out + (size_t) ent_dst[c0 + j] * L.n_embd;
                            dst[r0] = a0; dst[r1] = a1; dst[r2] = a2; dst[r3] = a3;
                        }
                    }
                };
                switch (cn) {
                    case 1: pass4(std::integral_constant<int, 1>{}); break;
                    case 2: pass4(std::integral_constant<int, 2>{}); break;
                    case 3: pass4(std::integral_constant<int, 3>{}); break;
                    default: pass4(std::integral_constant<int, 4>{}); break;
                }
                continue;
            }
        }
""" + old_down_loop

old_gu_loop = """        } else {
            for (int p = 0; p < kPasses; ++p) {"""

new_gu_loop = """        } else if constexpr (NT == 512 && kSplit<TG>) {
            const int i0 = warp, i1 = warp + 16, i2 = warp + 32, i3 = warp + 48;
            const uint8_t* w0 = wrow(i0);
            const uint8_t* w1 = wrow(i1);
            const uint8_t* w2 = wrow(i2);
            const uint8_t* w3 = wrow(i3);
            auto pass4 = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC], s2[NTC], s3[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; s2[j] = 0.0f; s3[j] = 0.0f; }
                for (int k = lane; k < nb * F::ipb; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const auto rw0 = Split<TG>::template load<kStageSplit>(w0, kbx, iqs, (const uint32_t*) sgrid);
                    const auto rw1 = Split<TG>::template load<kStageSplit>(w1, kbx, iqs, (const uint32_t*) sgrid);
                    const auto rw2 = Split<TG>::template load<kStageSplit>(w2, kbx, iqs, (const uint32_t*) sgrid);
                    const auto rw3 = Split<TG>::template load<kStageSplit>(w3, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                        s0[j] += Split<TG>::apply(rw0, xk, iqs);
                        s1[j] += Split<TG>::apply(rw1, xk, iqs);
                        s2[j] += Split<TG>::apply(rw2, xk, iqs);
                        s3[j] += Split<TG>::apply(rw3, xk, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a0 = warp_sum(s0[j]), a1 = warp_sum(s1[j]);
                    const float a2 = warp_sum(s2[j]), a3 = warp_sum(s3[j]);
                    if (lane == 0) {
                        res[j][i0] = a0; res[j][i1] = a1;
                        res[j][i2] = a2; res[j][i3] = a3;
                    }
                }
            };
            switch (cn) {
                case 1: pass4(std::integral_constant<int, 1>{}); break;
                case 2: pass4(std::integral_constant<int, 2>{}); break;
                case 3: pass4(std::integral_constant<int, 3>{}); break;
                default: pass4(std::integral_constant<int, 4>{}); break;
            }
        } else {
            for (int p = 0; p < kPasses; ++p) {"""

old_nt512_gu = """        const bool nt512 = gu_nt512() && L.n_embd == 2048 && (L.gu_type == 8 || (L.gu_type >= 10 && L.gu_type <= 13)
#ifdef STRATA_Q6K_EXPERTS
                                                                || L.gu_type == 14
#endif
                                                                );   // K-quant / Q8_0 gate-up of Qwen4's width: 16 warps a block (STRATA_GU_NT512=1)
        if (nt512) {
            switch (L.gu_type) {
                case 8:  native_gu_fused_kernel<8, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 10: native_gu_fused_kernel<10, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 11: native_gu_fused_kernel<11, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 12: native_gu_fused_kernel<12, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 13: native_gu_fused_kernel<13, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#ifdef STRATA_Q6K_EXPERTS
                case 14: native_gu_fused_kernel<14, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#endif
                default: break;
            }
        } else"""

new_nt512_gu = """        const bool nt512 = gu_nt512() && L.n_embd == 2048 && (L.gu_type == 8 || (L.gu_type >= 10 && L.gu_type <= 13) || L.gu_type == 20 || L.gu_type == 23
#ifdef STRATA_Q6K_EXPERTS
                                                                || L.gu_type == 14
#endif
                                                                );   // K-quant / Q8_0 / IQ4 gate-up of Qwen4's width: 16 warps a block (STRATA_GU_NT512=1)
        if (nt512) {
            switch (L.gu_type) {
                case 8:  native_gu_fused_kernel<8, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 10: native_gu_fused_kernel<10, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 11: native_gu_fused_kernel<11, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 12: native_gu_fused_kernel<12, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 13: native_gu_fused_kernel<13, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 20: native_gu_fused_kernel<20, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 23: native_gu_fused_kernel<23, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#ifdef STRATA_Q6K_EXPERTS
                case 14: native_gu_fused_kernel<14, 512><<<gl, 512, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#endif
                default: break;
            }
        } else"""

for name, o, n in [("down_loop", old_down_loop, new_down_loop), ("gu_loop", old_gu_loop, new_gu_loop), ("nt512_gu", old_nt512_gu, new_nt512_gu)]:
    assert o in s, f"Missing {name} in iq_kernels.cu"
    s = s.replace(o, n, 1)

p.write_text(s)
print("Successfully patched iq_kernels.cu")
