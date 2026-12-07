from pathlib import Path

p = Path("/data/yihongzhu/qwen4_bench_20261207/strata-src/engine/src/program/generate.cpp")
s = p.read_text()

old_dfr = """                if (df2_deferred) {   // the draft skipped for a long lookup match: the lookup if the policy takes it, else the draft now (same taps and rows)
                    df2_deferred = false;
                    const int kd = sfx.propose(S_look - 1, sbuf.data());
                    const int md = sfx.last_match();
                    const strata::spec::DraftPolicy::Pick pk = kd > 0 ? policy.choose(S_mtp, kd, md) : strata::spec::DraftPolicy::Pick{};
                    if (kd > 0 && pk.lookup) {
                        dfr_lookup = true; dfr_T = pk.t; dfr_match = md;
                        if (!df2.context(ver.tap_dev(), dfr_n, dfr_pos, err)) { std::printf("ERR %s\\n", err.c_str()); return 1; }
                    } else {"""

new_dfr = """                if (df2_deferred) {   // the draft skipped for a long lookup match: the lookup if the policy takes it, else the draft now (same taps and rows)
                    df2_deferred = false;
                    const int kd = sfx.propose(S_look - 1, sbuf.data());
                    const int md = sfx.last_match();
                    const strata::spec::DraftPolicy::Pick pk = kd > 0 ? policy.choose(2, kd, md) : strata::spec::DraftPolicy::Pick{};
                    if (kd > 0 && pk.lookup) {
                        dfr_lookup = true; dfr_T = pk.t; dfr_match = md;
                        if (!df2.context_async(ver.tap_dev(), dfr_n, dfr_pos, err)) { std::printf("ERR %s\\n", err.c_str()); return 1; }
                        keep_pending = true;
                        if (ss.ple.ready() && ss.ple.table != nullptr) {
                            int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
                            auto pf = [&](int32_t tok) {
                                uint32_t rows16[strata::kernels::PLE_N_HEADS];
                                strata::kernels::ngram_rows(&tok, prev, 1, ss.ple.consts, rows16);
                                prev[0] = prev[1];
                                prev[1] = tok;
                                ss.ple.table->prefetch_rows(rows16);
                            };
                            pf(dfr_anchor);
                            for (int i = 0; i < std::min(dfr_T - 1, kd); ++i) pf(sbuf[(size_t) i]);
                        }
                    } else {"""

old_cond = "if (k > 0 && (probabilistic || !draft_on || sbuf[0] == drafts[0])) {"
new_cond = "if (k > 0 && (probabilistic || !draft_on || sbuf[0] == drafts[0] || sfx.last_source() == 2 || (sfx_match >= 4 && dprob[0] < 0.85f))) {"

assert old_dfr in s, "Missing old_dfr"
assert old_cond in s, "Missing old_cond"
s = s.replace(old_dfr, new_dfr, 1).replace(old_cond, new_cond, 1)
p.write_text(s)
print("Patched generate.cpp successfully")
