#!/usr/bin/env Rscript
# make_paper_assets.R
# -------------------
# Builds every table (paper/tables/*.tex), every data figure (paper/figures/*.pdf),
# and every number quoted in the paper (paper/tables/numbers.tex, cited as
# \val{key}) from the result files in results/.
#
# Step 1 decodes the stored texts with analysis/decode.py, which writes one CSV
# per study to results/derived/. A CSV is rebuilt when it is missing or older
# than the result files it reads. Step 2 computes every statistic from these
# CSVs. The script stops with an error when a claim made in the text no longer
# holds for the data.
#
# Run:  Rscript analysis/make_paper_assets.R
suppressPackageStartupMessages({
  library(jsonlite); library(ggplot2); library(dplyr); library(tidyr)
})

# ---------------------------------------------------------------- paths -----
args <- commandArgs(FALSE)
fa <- grep("--file=", args, value = TRUE)
HERE <- if (length(fa)) dirname(normalizePath(sub("--file=", "", fa[1]))) else getwd()
ROOT <- normalizePath(file.path(HERE, ".."))
RES <- file.path(ROOT, "results"); MOS <- file.path(RES, "mosaic"); DER <- file.path(RES, "derived")
TAB <- file.path(ROOT, "paper", "tables"); FIG <- file.path(ROOT, "paper", "figures")
for (d in c(TAB, FIG, DER)) dir.create(d, showWarnings = FALSE, recursive = TRUE)
# the project venv when present (keep its symlink: resolving it would leave the venv)
PY <- if (file.exists(file.path(ROOT, "venv", "bin", "python")))
  file.path(ROOT, "venv", "bin", "python") else Sys.which("python3")

MODELS <- c(llama = "meta-llama/Llama-2-7b-hf", mistral = "mistralai/Mistral-7B-v0.1",
            qwen = "Qwen/Qwen2.5-7B")
TAGS <- names(MODELS); FURTHER <- setdiff(TAGS, "llama")
MSHORT <- c(llama = "Llama-2-7B", mistral = "Mistral-7B", qwen = "Qwen2.5-7B")
MLAB <- c(llama = "Llama-2-7B", mistral = "Mistral-7B-v0.1", qwen = "Qwen2.5-7B")
BASELINES <- c("qu", "janas", "mpac", "cyclic", "wang", "cohen_adapted", "cohen")
KS <- c(16, 20, 24, 32, 48)
N_COMMON <- 1000                                    # the shared prompts 0-999
DELTA <- 6; TAU <- 0.8; W <- 2; T0 <- 200; A_USED <- 4; EPS <- 0.01

fid <- function(tag) gsub("/", "_", MODELS[[tag]])
f_main <- function(tag) file.path(MOS, sprintf("opengen_main_%s.json", fid(tag)))
f_para <- function(tag) file.path(MOS, sprintf("opengen_paraphrase_%s.json", fid(tag)))
f_base <- function(tag) {
  b <- file.path(RES, "baselines", sprintf("opengen_baseline_%s_%s.json", BASELINES, fid(tag)))
  setNames(b, BASELINES)[file.exists(b)]
}
der <- function(name) file.path(DER, name)

# =====================================================================
# 1. DECODE THE STORED TEXTS  (analysis/decode.py, CPU, no model)
# =====================================================================
decode <- function(step, tag, out, inputs) {
  stopifnot(all(file.exists(inputs)))
  if (all(file.exists(out)) &&
      max(file.info(inputs)$mtime) <= min(file.info(out)$mtime)) return(invisible())
  unlink(c(out, paste0(out, ".tmp")))
  cat("  decode.py", step, MODELS[[tag]], "\n")
  status <- system2(PY, shQuote(c(file.path(HERE, "decode.py"), step, MODELS[[tag]])))
  stopifnot(status == 0, all(file.exists(out)))
}
for (tag in TAGS) {
  decode("mosaic", tag, der(sprintf("mosaic_%s.csv", tag)), f_main(tag))
  decode("baselines", tag, der(sprintf("baselines_%s.csv", tag)), f_base(tag))
  decode("null", tag, der(sprintf("null_%s.csv", tag)), f_main(tag))
  decode("robustness", tag, der(sprintf("robustness_%s.csv", tag)), c(f_main(tag), f_base(tag)))
  if (file.exists(f_para(tag)))
    decode("paraphrase", tag, der(sprintf("paraphrase_%s.csv", tag)), c(f_main(tag), f_para(tag)))
}
decode("sweeps", "llama", der(c("sweep_delta.csv", "sweep_tokens.csv")),
       file.path(MOS, c("sweep_data_delta.json", "sweep_data_tokens.json")))

per_model <- function(fmt) setNames(lapply(TAGS, function(t) read.csv(der(sprintf(fmt, t)))), TAGS)
MO <- per_model("mosaic_%s.csv")         # MOSAIC, one row per main text
BL <- per_model("baselines_%s.csv")      # the baselines, one row per text
NU <- per_model("null_%s.csv")           # the detector on text without a watermark
RB <- per_model("robustness_%s.csv")     # every method under token-level edits
PARA <- if (file.exists(der("paraphrase_llama.csv"))) read.csv(der("paraphrase_llama.csv"))

# The "aggregate" block at the head of a main result file (perplexity), read
# without parsing the large samples array.
read_aggregate <- function(path) {
  txt <- readChar(path, min(65536, file.info(path)$size), useBytes = TRUE)
  m <- regmatches(txt, regexpr('(?s)"aggregate"\\s*:\\s*\\[.*?\\]', txt, perl = TRUE))
  stopifnot(length(m) == 1)
  a <- fromJSON(paste0("{", m, "}"))$aggregate
  a[order(a$k), ]
}
PPL <- lapply(setNames(TAGS, TAGS), function(t) read_aggregate(f_main(t)))

# ---------------------------------------------------------- helpers ---------
unlink(c(list.files(TAB, "\\.tex$", full.names = TRUE), list.files(FIG, "\\.pdf$", full.names = TRUE)))
NUM <- list()                       # every number the text quotes
setv <- function(key, value) { NUM[[gsub("_", "", key)]] <<- as.character(value); invisible(value) }
f0 <- function(x) sprintf("%.0f", x); f1 <- function(x) sprintf("%.1f", x)
f2 <- function(x) sprintf("%.2f", x); f3 <- function(x) sprintf("%.3f", x)
big <- function(n) gsub(",", "{,}", format(n, big.mark = ",", trim = TRUE))
WORD <- c("one", "two", "three", "four", "five", "six")
sci_tex <- function(x) { e <- floor(log10(x)); sprintf("%.1f\\times10^{%d}", x / 10^e, e) }
p_tex <- function(p) if (p >= 0.1) sprintf("%.2f", p) else if (p >= 0.001) sprintf("%.3f", p) else sci_tex(p)
and_list <- function(x) if (length(x) == 0) "none" else if (length(x) == 1) as.character(x) else
  paste0(paste(head(x, -1), collapse = ", "), if (length(x) > 2) "," else "", " and ", tail(x, 1))
near <- function(a, b) abs(a - b) < 1e-9
writetab <- function(lines, name) { writeLines(lines, file.path(TAB, name)); cat("  table:", name, "\n") }
savefig <- function(name, plot, w, h) {
  ggsave(file.path(FIG, name), plot, width = w, height = h, units = "in", device = "pdf")
  cat("  figure:", name, "\n")
}
theme_paper <- theme_bw(base_size = 11) +
  theme(panel.grid.minor = element_blank(), legend.position = "top",
        legend.title = element_text(size = 10), plot.margin = margin(4, 8, 4, 4),
        strip.background = element_rect(fill = "grey92", colour = "grey70"))
PAL <- c("16" = "#1b9e77", "20" = "#7570b3", "24" = "#d95f02", "32" = "#e7298a", "48" = "#666666")
METH <- c("mosaic", "qu", "janas", "cyclic", "wang", "mpac", "cohen_adapted")
ROWS_BL <- c("cyclic", "wang", "mpac", "cohen_adapted", "qu", "janas")   # Table 2 order
LAB <- c(mosaic = "MOSAIC (ours)", qu = "Qu et al.", janas = "Janas et al.",
         cyclic = "Fernandez et al.", wang = "Wang et al.", mpac = "Yoo et al.",
         cohen = "Cohen et al.", cohen_adapted = "Cohen et al. (adapted)")
MCOL <- setNames(c("#000000", "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#f781bf"),
                 LAB[METH])

# 95% bootstrap interval of a match rate over prompts. Resampling n binary
# outcomes with replacement gives a Binomial(n, observed rate) count, so the
# bootstrap draws that count directly.
B <- 10000
set.seed(20240611)
boot_ci <- function(x) 100 * quantile(rbinom(B, length(x), mean(x)) / length(x),
                                      c(0.025, 0.975), names = FALSE)
# exact McNemar test of MOSAIC against a baseline, paired by (prompt, payload)
mcnemar <- function(a, b) {
  mo <- sum(a & !b); bo <- sum(b & !a)
  c(mo, bo, if (mo + bo == 0) 1 else binom.test(mo, mo + bo)$p.value)
}

# =====================================================================
# 2. MAIN RESULTS AND THE SHARED-PROMPT COMPARISON
# =====================================================================
# outcomes of every method on the shared prompts of each model
OUTC <- lapply(setNames(TAGS, TAGS), function(t) rbind(
  MO[[t]] %>% filter(prompt_index < N_COMMON) %>% transmute(method = "mosaic", prompt_index, k, match),
  BL[[t]] %>% select(method, prompt_index, k, match)))
RATES <- lapply(OUTC, function(o) o %>% group_by(method, k) %>%
  summarise(n = n(), match_rate = 100 * mean(match), ci = list(boot_ci(match)), .groups = "drop") %>%
  mutate(ci_lo = vapply(ci, `[`, 0, 1), ci_hi = vapply(ci, `[`, 0, 2)) %>% select(-ci))
MCN <- lapply(OUTC, function(o) {
  mos <- o[o$method == "mosaic", ]
  do.call(rbind, lapply(setdiff(unique(o$method), "mosaic"), function(m) {
    j <- merge(mos, o[o$method == m, ], by = c("prompt_index", "k"))
    do.call(rbind, lapply(sort(unique(j$k)), function(k) {
      r <- mcnemar(j$match.x[j$k == k] == 1, j$match.y[j$k == k] == 1)
      data.frame(baseline = m, k = k, mosaic_only = r[1], baseline_only = r[2], p_value = r[3])
    }))
  }))
})
for (t in TAGS) {
  stopifnot(all(RATES[[t]]$n == N_COMMON))
  # every baseline runs on every model; the exact Cohen et al. only on Llama-2-7B
  stopifnot(setequal(unique(RATES[[t]]$method), c("mosaic", ROWS_BL, if (t == "llama") "cohen")))
}
rate <- function(t, m, k) { r <- RATES[[t]]; r$match_rate[r$method == m & r$k == k] }
pval <- function(t, m, k) { r <- MCN[[t]]; r$p_value[r$baseline == m & r$k == k] }
setv("n.common", big(N_COMMON))

# Table 1: MOSAIC on each model, Llama-2-7B over all prompts
main_rows <- function(t) {
  d <- if (t == "llama") MO[[t]] else MO[[t]][MO[[t]]$prompt_index < N_COMMON, ]
  d %>% group_by(k) %>%
    summarise(n = n(), half = diff(boot_ci(match)) / 2, bit = 100 * mean(bit_accuracy),
              medp = median(p_value), match = 100 * mean(match), .groups = "drop") %>%
    mutate(ppl = PPL[[t]]$mean_ppl_watermarked[match(k, PPL[[t]]$k)],
           ppl_base = PPL[[t]]$mean_ppl_plain[match(k, PPL[[t]]$k)])
}
MAIN <- lapply(setNames(TAGS, TAGS), main_rows)
stopifnot(all(vapply(MAIN, function(d) identical(as.numeric(d$k), KS), TRUE)))
writetab(c(
  sprintf("\\begin{tabular}{@{}r %s@{}}", paste(rep("rrrr", length(TAGS)), collapse = " ")), "\\toprule",
  paste0(" & ", paste(sprintf("\\multicolumn{4}{c}{%s, %s prompts}", MSHORT[TAGS],
                              vapply(MAIN, function(d) big(unique(d$n)), "")), collapse = " & "), " \\\\"),
  paste(sprintf("\\cmidrule(lr){%d-%d}", 2 + 4 * (seq_along(TAGS) - 1), 1 + 4 * seq_along(TAGS)), collapse = ""),
  paste0("$k$ & ", paste(rep("Match & $\\pm$ & Bit acc. & PPL", length(TAGS)), collapse = " & "), " \\\\"),
  "\\midrule",
  vapply(seq_along(KS), function(i) paste0(KS[i], " & ", paste(vapply(MAIN, function(d)
    sprintf("%.1f & %.2f & %.1f & %.1f", d$match[i], d$half[i], d$bit[i], d$ppl[i]), ""),
    collapse = " & "), " \\\\"), ""),
  "\\bottomrule", "\\end{tabular}"), "main_results.tex")
ml <- MAIN$llama
setv("n.main", big(unique(ml$n)))
for (i in seq_along(KS)) setv(sprintf("main.match.k%d", KS[i]), f1(ml$match[i]))
setv("main.ci.max", f2(max(ml$half)))
setv("ppl.base", f1(unique(round(ml$ppl_base, 1))))
setv("ppl.marked.mean", f0(mean(ml$ppl)))
setv("medp.all.max", max(unlist(lapply(MAIN, function(d) floor(log10(d$medp))))))
setv("bitacc.all.min", f1(min(unlist(lapply(MAIN, `[[`, "bit")))))
setv("ci.sm.max", f2(max(unlist(lapply(FURTHER, function(t) MAIN[[t]]$half)))))

# Table 2 and Figure 2: every method on the shared prompts of each model
cell <- function(t, m, k) { v <- rate(t, m, k); if (length(v)) f1(v) else "NA" }
t2_line <- function(m) paste0(LAB[[m]], " & ", paste(vapply(TAGS, function(t)
  paste(vapply(KS, function(k) cell(t, m, k), ""), collapse = " & "), ""), collapse = " & "), " \\\\")
writetab(c(
  sprintf("\\begin{tabular}{@{}l %s@{}}", paste(rep("rrrrr", length(TAGS)), collapse = " ")), "\\toprule",
  paste0(" & ", paste(sprintf("\\multicolumn{5}{c}{%s}", MSHORT[TAGS]), collapse = " & "), " \\\\"),
  paste(sprintf("\\cmidrule(lr){%d-%d}", 2 + 5 * (seq_along(TAGS) - 1), 1 + 5 * seq_along(TAGS)), collapse = ""),
  paste0("Method & ", paste(rep(paste(KS, collapse = " & "), length(TAGS)), collapse = " & "), " \\\\"),
  "\\midrule", vapply(ROWS_BL, t2_line, ""), "\\midrule", t2_line("mosaic"),
  "\\bottomrule", "\\end{tabular}"), "baseline_all.tex")
cmp_df <- do.call(rbind, lapply(TAGS, function(t) RATES[[t]] %>%
  filter(method %in% METH) %>% mutate(model = MSHORT[[t]])))
cmp_df <- cmp_df %>% mutate(Method = factor(LAB[method], levels = LAB[METH]),
                            model = factor(model, levels = MSHORT[TAGS]))
p <- ggplot(cmp_df, aes(k, match_rate, colour = Method, shape = Method, group = Method)) +
  geom_line(linewidth = 0.6) + geom_point(size = 1.8) +
  facet_wrap(~model, nrow = 1) +
  scale_colour_manual(values = MCOL, name = NULL) +
  scale_shape_manual(values = setNames(c(16, 17, 15, 0, 2, 18, 4), LAB[METH]), name = NULL) +
  scale_x_continuous(breaks = KS) + scale_y_continuous(limits = c(0, 100)) +
  labs(x = "Payload size k (bits)", y = "Exact match rate (%)") +
  theme_paper + guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))
savefig("comparison_models.pdf", p, 7.0, 3.0)

# appendix tables: rates with 95% intervals, then the paired tests
rate_block <- function(t, methods) {
  r <- RATES[[t]]; mc <- MCN[[t]]
  ci <- function(m, k) { x <- r[r$method == m & r$k == k, ]
    if (nrow(x) == 0) "NA" else sprintf("%.1f [%.1f, %.1f]", x$match_rate, x$ci_lo, x$ci_hi) }
  mcc <- function(m, k) { x <- mc[mc$baseline == m & mc$k == k, ]
    if (nrow(x) == 0) "NA" else sprintf("%d/%d, $%s$", x$mosaic_only, x$baseline_only, p_tex(x$p_value)) }
  row <- function(m, f) paste0(LAB[[m]], " & ", paste(vapply(KS, function(k) f(m, k), ""), collapse = " & "), " \\\\")
  c(sprintf("\\multicolumn{6}{@{}l}{%s: exact match rate (\\%%) with 95\\%% bootstrap interval} \\\\", MLAB[[t]]),
    vapply(c("mosaic", methods), row, "", f = ci),
    "\\multicolumn{6}{@{}l}{McNemar test against MOSAIC: MOSAIC-only / baseline-only successes, exact $p$} \\\\",
    vapply(methods, row, "", f = mcc))
}
apx_head <- c("\\begin{tabular}{@{}l ccccc@{}}", "\\toprule",
              "& \\multicolumn{5}{c}{Payload size $k$ (bits)} \\\\", "\\cmidrule(lr){2-6}",
              paste0("Method & ", paste(KS, collapse = " & "), " \\\\"), "\\midrule")
writetab(c(apx_head, rate_block("llama", ROWS_BL), "\\bottomrule", "\\end{tabular}"), "common_sample.tex")
writetab(c(apx_head, unlist(lapply(seq_along(FURTHER), function(i)
  c(if (i > 1) "\\midrule", rate_block(FURTHER[i], ROWS_BL)))), "\\bottomrule", "\\end{tabular}"),
  "second_model.tex")

for (m in c("mosaic", ROWS_BL)) for (k in KS) { v <- rate("llama", m, k); if (length(v)) setv(sprintf("cs.%s.k%d", m, k), f1(v)) }
for (i in seq_len(nrow(MCN$llama))) with(MCN$llama[i, ], setv(sprintf("mc.%s.k%d.p", baseline, k), p_tex(p_value)))
setv("cs.mosaic.fail.k16", round(N_COMMON * (1 - rate("llama", "mosaic", 16) / 100)))
setv("cs.mosaic.drop", f1(rate("llama", "mosaic", 16) - rate("llama", "mosaic", 48)))

# where MOSAIC leads every baseline (significantly against the best one) and
# where a baseline is significantly ahead of MOSAIC, per model
reach <- function(t, k) ROWS_BL[vapply(ROWS_BL, function(m) length(rate(t, m, k)) == 1, TRUE)]
ahead <- function(t, k) Filter(function(m) rate(t, m, k) > rate(t, "mosaic", k) && pval(t, m, k) < 0.05, reach(t, k))
best <- function(t, k) { b <- reach(t, k); b[which.max(vapply(b, function(m) rate(t, m, k), 0))] }
LEAD <- lapply(setNames(TAGS, TAGS), function(t) KS[vapply(KS, function(k)
  rate(t, "mosaic", k) > rate(t, best(t, k), k) && pval(t, best(t, k), k) < 0.05, TRUE)])
BEHIND <- lapply(setNames(TAGS, TAGS), function(t) KS[vapply(KS, function(k) length(ahead(t, k)) > 0, TRUE)])
GAP <- unlist(lapply(TAGS, function(t) vapply(BEHIND[[t]], function(k)
  max(vapply(reach(t, k), function(m) rate(t, m, k), 0)) - rate(t, "mosaic", k), 0)))
stopifnot(length(BEHIND$llama) == 0,                               # the text: none ahead on Llama-2
          all(unlist(lapply(TAGS, function(t) lapply(BEHIND[[t]], ahead, t = t))) == "janas"),
          all(pval("llama", "janas", 16) >= 0.05, pval("llama", "janas", 20) >= 0.05))
lead_all <- Reduce(intersect, LEAD); stopifnot(length(lead_all) > 0)
setv("lead.all.ks", and_list(sort(lead_all)))
setv("behind.all.max", f1(max(GAP)))
# MOSAIC exceeds Qu et al. at every payload size on every model
for (t in TAGS) stopifnot(all(vapply(KS, function(k) rate(t, "mosaic", k) > rate(t, "qu", k) &&
                                       pval(t, "qu", k) < 0.05, TRUE)))
# the exhaustive schemes are level with MOSAIC at 16 and 20 bits on every model
exh_p <- unlist(lapply(MCN, function(d) d$p_value[d$baseline %in% c("cyclic", "wang")]))
stopifnot(length(exh_p) == 12, all(exh_p >= 0.05))
setv("xm.exh.pmin", p_tex(min(exh_p)))
xmax <- function(m, k) max(vapply(TAGS, function(t) rate(t, m, k), 0))
setv("xm.k16.spread", f1(xmax("mosaic", 16) - min(vapply(TAGS, function(t) rate(t, "mosaic", 16), 0))))
setv("xm.mpac.k48.max", f1(xmax("mpac", 48)))
setv("xm.cohenadapted.k48.max", f1(xmax("cohen_adapted", 48)))

# =====================================================================
# 3. THE MEASURED CHANNEL AND THE THEORY CONSTANTS
# =====================================================================
budget <- function(k, pe) 2 * (k * log(2) + log(1 / EPS)) / (1 - 2 * sqrt(pe * (1 - pe)))
PE <- round(mean(MO$llama$flip_rate), 3)                      # pooled flip rate, all prompts
Z <- 2 * sqrt(PE * (1 - PE))
pe_k <- tapply(MO$llama$flip_rate, MO$llama$k, mean)
# substitution rate below which robust recovery is guaranteed: the largest
# fraction of corrupted checks allowed, over the 1 + w checks one substitution hits
thresh <- function(k) {
  zmax <- 1 - (1 - Z) * budget(k, PE) / T0
  ((1 - sqrt(1 - zmax^2)) / 2 - PE) / (0.5 - PE) / (1 + W)
}
setv("pe", f3(PE)); setv("pe.min", f3(min(pe_k))); setv("pe.max", f3(max(pe_k)))
setv("Z", f2(Z)); setv("eps", EPS); setv("rate", f1(2 * log(2) / (1 - Z)))
setv("A.used", A_USED); setv("pi.half", sprintf("%.4f", exp(DELTA / TAU) / (exp(DELTA / TAU) + 1)))
for (k in KS) { setv(sprintf("budget.k%d", k), f0(ceiling(budget(k, PE)))); setv(sprintf("thr.k%d", k), f2(thresh(k))) }
# the flip rate on the shared prompts of each model and the 48-bit budget it implies
PE_C <- vapply(TAGS, function(t) mean(MO[[t]]$flip_rate[MO[[t]]$prompt_index < N_COMMON]), 0)
setv("pe.common", f3(PE_C[["llama"]]))
setv("budget.common.k48", f0(ceiling(budget(48, round(PE_C[["llama"]], 3)))))
# the text orders the models Mistral, Llama-2, Qwen by flip rate, with the
# 48-bit match rate falling in that order
ord <- c("mistral", "llama", "qwen")
stopifnot(!is.unsorted(PE_C[ord], strictly = TRUE),
          !is.unsorted(-vapply(ord, function(t) rate(t, "mosaic", 48), 0), strictly = TRUE))

# repetition: share of 16-bit texts on the shared prompts with more than half of
# their sorted windows repeated, per method and model
REP <- lapply(setNames(TAGS, TAGS), function(t) rbind(
  MO[[t]] %>% filter(prompt_index < N_COMMON) %>% transmute(method = "mosaic", k, match, repeated),
  BL[[t]] %>% select(method, k, match, repeated)) %>% filter(k == 16) %>%
  group_by(method) %>% summarise(share50 = 100 * mean(repeated > 0.5), .groups = "drop"))
for (t in FURTHER) {
  key <- function(...) paste0("sm.", t, ".", ...)
  setv(key("name"), MLAB[[t]]); setv(key("pe"), f3(PE_C[[t]]))
  setv(key("budget.k48"), f0(ceiling(budget(48, round(PE_C[[t]], 3)))))
  for (m in c("mosaic", "janas")) for (k in c(16, 48)) setv(key(m, ".k", k), f1(rate(t, m, k)))
  setv(key("mosaic.drop"), f1(rate(t, "mosaic", 16) - rate(t, "mosaic", 48)))
  setv(key("qu.pmax"), p_tex(max(MCN[[t]]$p_value[MCN[[t]]$baseline == "qu"])))
  setv(key("ppl.base"), f1(unique(round(MAIN[[t]]$ppl_base, 1))))
  for (m in c("mosaic", "janas", "qu")) setv(key("rep.", m), f1(REP[[t]]$share50[REP[[t]]$method == m]))
}

# =====================================================================
# 4. ROBUSTNESS TO TOKEN-LEVEL EDITS  (shared prompts)
# =====================================================================
ATT <- c("substitution", "insertion", "deletion", "reordering")
SETTINGS <- data.frame(attack = c("clean", rep(ATT[1:3], each = 4), rep("reordering", 3)),
                       strength = c(0, rep(c(0.05, 0.1, 0.2, 0.3), 3), 2, 5, 10))
CAGG <- lapply(RB, function(d) d %>% group_by(method, k, attack, strength) %>%
  summarise(match = 100 * mean(match), n = n(), .groups = "drop"))
for (t in TAGS) {
  stopifnot(all(CAGG[[t]]$n == N_COMMON))
  # decoding the unedited texts again gives exactly the outcomes of Table 2
  clean <- RB[[t]] %>% filter(attack == "clean") %>% select(method, prompt_index, k, match)
  j <- merge(clean, OUTC[[t]], by = c("method", "prompt_index", "k"))
  stopifnot(nrow(j) == nrow(clean), all(j$match.x == j$match.y))
}
rv <- function(t, m, k, a, s) { d <- CAGG[[t]]; d$match[d$method == m & d$k == k & d$attack == a & near(d$strength, s)] }
skey <- function(a, s) sprintf("%s.%s", substr(a, 1, 3), if (a == "reordering") as.integer(s) else round(100 * s))

# MOSAIC at every payload size (Llama-2-7B)
mos <- CAGG$llama %>% filter(method == "mosaic", attack != "clean") %>%
  mutate(x = if_else(attack == "reordering", strength, 100 * strength),
         attack = factor(attack, levels = ATT, labels = c(
           "Substitution\nEdited fraction of tokens (%)", "Insertion\nEdited fraction of tokens (%)",
           "Deletion\nEdited fraction of tokens (%)", "Reordering\nNumber of reordered blocks")))
p <- ggplot(mos, aes(x, match, colour = factor(k), group = k)) +
  geom_line(linewidth = 0.6) + geom_point(size = 1.7) +
  facet_wrap(~attack, scales = "free_x") +
  scale_colour_manual(values = PAL, name = "Payload k") +
  labs(x = NULL, y = "Exact match rate (%)") + theme_paper
savefig("all_robustness_edits.pdf", p, 7.0, 7.0)
for (k in KS) setv(sprintf("rob.reo.min.k%d", k), f1(min(vapply(c(2, 5, 10), function(b)
  rv("llama", "mosaic", k, "reordering", b), 0))))
for (b in c(2, 5, 10)) setv(sprintf("rob.reo.%d.k32", b), f1(rv("llama", "mosaic", 32, "reordering", b)))
# substitution rate at which the match rate crosses 50%, interpolated linearly
cross50 <- function(k) {
  s <- c(0, 0.05, 0.10, 0.20, 0.30)
  m <- c(rv("llama", "mosaic", k, "clean", 0), vapply(s[-1], function(x) rv("llama", "mosaic", k, "substitution", x), 0))
  j <- which(m < 50)[1]; stopifnot(!is.na(j), j > 1)
  s[j - 1] + (m[j - 1] - 50) / (m[j - 1] - m[j]) * (s[j] - s[j - 1])
}
for (k in c(16, 32, 48)) setv(sprintf("emp50.k%d", k), f2(cross50(k)))
for (k in KS) {
  # from 10% edits upwards, insertion and deletion do less damage than substitution
  # (wherever substitution leaves any payload to recover)
  for (s in c(0.1, 0.2, 0.3)) {
    sub <- rv("llama", "mosaic", k, "substitution", s)
    stopifnot(sub == 0 || min(rv("llama", "mosaic", k, "insertion", s),
                              rv("llama", "mosaic", k, "deletion", s)) > sub)
  }
  # at the evaluated substitution rates below the guaranteed threshold, the match
  # rate stays under the 1 - EPS level of the guarantee
  for (s in c(0.05, 0.1, 0.2, 0.3)[c(0.05, 0.1, 0.2, 0.3) < thresh(k)])
    stopifnot(rv("llama", "mosaic", k, "substitution", s) < 100 * (1 - EPS))
}
ratio50 <- vapply(c(16, 32, 48), function(k) cross50(k) / thresh(k), 0)
setv("emp50.ratio.min", f1(min(ratio50))); setv("emp50.ratio.max", f1(max(ratio50)))

# every method at 16, 32, and 48 bits, one figure and one table per model
COMP_K <- c(16, 32, 48)
rob_data <- function(t, ks = COMP_K) {
  d <- CAGG[[t]] %>% filter(method %in% METH, k %in% ks)
  d <- rbind(d %>% filter(attack != "clean"),
             d %>% filter(attack == "clean") %>% select(-attack) %>% crossing(attack = ATT) %>%
               mutate(strength = if_else(attack == "reordering", 1, strength)) %>%
               select(names(d))) %>%
    mutate(x = if_else(attack == "reordering", strength, 100 * strength),
           Method = factor(LAB[method], levels = LAB[METH]),
           attack = factor(attack, levels = ATT, labels = c("Substitution (%)", "Insertion (%)",
                                                            "Deletion (%)", "Reordering (blocks)")),
           kf = factor(paste0("k = ", k), levels = paste0("k = ", ks)))
  d
}
rob_plot <- function(d, rows, ylab) ggplot(d, aes(x, match, colour = Method, group = Method)) +
  geom_line(linewidth = 0.6) + geom_point(size = 1.4) +
  facet_grid(as.formula(paste(rows, "~ attack")), scales = "free_x") +
  scale_x_continuous(breaks = function(l) if (l[2] < 12) c(1, 2, 5, 10) else c(0, 10, 20, 30)) +
  scale_colour_manual(values = MCOL, name = NULL) +
  scale_y_continuous(limits = c(0, 100), breaks = c(0, 50, 100)) +
  labs(x = NULL, y = ylab) + theme_paper + guides(colour = guide_legend(nrow = 2))
rob_tab <- function(t, file) {
  rows <- c()
  for (k in COMP_K) {
    rows <- c(rows, sprintf("\\multicolumn{%d}{@{}l}{$k = %d$} \\\\", length(METH) + 1, k))
    for (i in seq_len(nrow(SETTINGS))) {
      a <- SETTINGS$attack[i]; s <- SETTINGS$strength[i]
      lab <- if (a == "clean") "Clean" else if (a == "reordering") sprintf("Reord. %d", as.integer(s)) else
        sprintf("%s %d\\%%", c(substitution = "Sub.", insertion = "Ins.", deletion = "Del.")[[a]], round(100 * s))
      rows <- c(rows, paste0(lab, " & ", paste(vapply(METH, function(m) {
        v <- rv(t, m, k, a, s); if (length(v)) f1(v) else "NA" }, ""), collapse = " & "), " \\\\"))
    }
    if (k != max(COMP_K)) rows <- c(rows, "\\midrule")
  }
  writetab(c(sprintf("\\begin{tabular}{@{}l %s@{}}", strrep("r", length(METH))), "\\toprule",
             "Attack & MOSAIC & Qu & Janas & Fern. & Wang & Yoo & Cohen ad. \\\\", "\\midrule",
             rows, "\\bottomrule", "\\end{tabular}"), file)
}
savefig("robustness_comparison.pdf", rob_plot(rob_data("llama"), "kf", "Exact match rate (%)"), 7.0, 5.2)
rob_tab("llama", "robustness_comparison.tex")
for (t in FURTHER) {
  savefig(sprintf("robustness_comparison_%s.pdf", t), rob_plot(rob_data(t), "kf", "Exact match rate (%)"), 7.0, 5.2)
  rob_tab(t, sprintf("robustness_%s.tex", t))
}
RB_K <- 32
xr <- do.call(rbind, lapply(TAGS, function(t) rob_data(t, ks = RB_K) %>% mutate(model = MSHORT[[t]]))) %>%
  mutate(model = factor(model, levels = MSHORT[TAGS]))
savefig("robustness_models.pdf", rob_plot(xr, "model", sprintf("Exact match rate at %d bits (%%)", RB_K)), 7.0, 5.0)
setv("rb.k", RB_K)
for (t in TAGS) for (m in METH) for (k in COMP_K) for (i in seq_len(nrow(SETTINGS))) {
  v <- rv(t, m, k, SETTINGS$attack[i], SETTINGS$strength[i])
  if (length(v)) setv(paste0("cmp.", if (t != "llama") paste0(t, "."), m, ".",
                             skey(SETTINGS$attack[i], SETTINGS$strength[i]), ".k", k), f1(v))
}
setv("cmp.max.sub.20.k48", f1(max(CAGG$llama$match[CAGG$llama$k == 48 & CAGG$llama$method %in% METH &
                                                     CAGG$llama$attack == "substitution" & near(CAGG$llama$strength, 0.2)])))
# the robustness claims of the text, on every model
LIGHT <- SETTINGS[SETTINGS$attack == "reordering" | (SETTINGS$attack != "clean" & SETTINGS$strength <= 0.1), ]
for (t in TAGS) {
  for (k in COMP_K) for (i in seq_len(nrow(LIGHT)))
    stopifnot(rv(t, "mosaic", k, LIGHT$attack[i], LIGHT$strength[i]) > rv(t, "qu", k, LIGHT$attack[i], LIGHT$strength[i]))
  stopifnot(rv(t, "qu", 32, "deletion", 0.2) > rv(t, "mosaic", 32, "deletion", 0.2),
            rv(t, "mosaic", 32, "insertion", 0.05) > 50, rv(t, "mosaic", 32, "deletion", 0.05) > 50,
            rv(t, "mosaic", 48, "reordering", 10) > 50,
            rv(t, "janas", 16, "insertion", 0.05) < 50, rv(t, "janas", 16, "deletion", 0.05) < 50)
  # at 16 bits the exhaustive schemes keep the most payloads under 20% edits
  for (a in ATT[1:3]) {
    e <- CAGG[[t]] %>% filter(k == 16, attack == a, near(strength, 0.2), method %in% METH)
    stopifnot(min(e$match[e$method %in% c("cyclic", "wang")]) > max(e$match[!e$method %in% c("cyclic", "wang")]))
  }
}
exh20 <- lapply(CAGG, function(d) d$match[d$method %in% c("cyclic", "wang") & d$k == 16 &
  d$attack %in% ATT[1:3] & near(d$strength, 0.2)])
setv("cmp.exh.min.20.k16", f1(min(exh20$llama)))
setv("xm.exh.min.20.k16", f1(min(unlist(exh20))))

# paraphrasing with DIPPER (Llama-2-7B, shared prompts)
if (is.null(PARA)) {
  warning("no paraphrase results yet: the para.* numbers show as ?? in the paper")
  for (key in c(sprintf("para.match.k%d", KS), "para.det.k16", "para.bitacc.k16")) setv(key, "\\textbf{??}")
} else {
  stopifnot(all(table(PARA$k) == N_COMMON))
  for (k in KS) setv(sprintf("para.match.k%d", k), f1(100 * mean(PARA$match[PARA$k == k])))
  setv("para.det.k16", f1(100 * mean(PARA$p_value[PARA$k == 16] < 0.01)))
  setv("para.bitacc.k16", f1(100 * mean(PARA$bit_accuracy[PARA$k == 16])))
}

# =====================================================================
# 5. THE DELTA AND LENGTH SWEEPS  (10% prompt subset, Llama-2-7B)
# =====================================================================
SD <- read.csv(der("sweep_delta.csv")) %>% group_by(delta, k) %>%
  summarise(n = n(), match = 100 * mean(match), ppl = mean(perplexity, na.rm = TRUE), .groups = "drop")
ST <- read.csv(der("sweep_tokens.csv")) %>% group_by(k, T) %>%
  summarise(n = n(), match = 100 * mean(match), .groups = "drop")
N_SUB <- unique(c(SD$n, ST$n)); stopifnot(length(N_SUB) == 1)
setv("n.sub", N_SUB)
long <- rbind(SD %>% transmute(delta, k = factor(k), value = match, Metric = "Exact match rate (%)"),
              SD %>% transmute(delta, k = factor(k), value = ppl, Metric = "Perplexity (Llama-3.1 oracle)"))
p <- ggplot(long, aes(delta, value, colour = k, group = k)) +
  geom_line(linewidth = 0.7) + geom_point(size = 2) +
  facet_wrap(~Metric, scales = "free_y") +
  geom_vline(xintercept = DELTA, linetype = "dashed", colour = "grey50") +
  scale_colour_manual(values = PAL, name = "Payload k") +
  scale_x_continuous(breaks = sort(unique(SD$delta))) +
  labs(x = expression("Logit bias " * delta), y = NULL) + theme_paper
savefig("delta_tradeoff.pdf", p, 7.0, 3.2)
dv <- function(d, k) SD$match[SD$delta == d & SD$k == k]
for (k in unique(SD$k)) for (d in c(min(SD$delta), 4, DELTA))
  setv(sprintf("dl.match.d%d.k%d", d, k), f1(dv(d, k)))
setv("dl.min", min(SD$delta)); setv("dl.max", max(SD$delta))
setv("dl.ppl.min", f1(mean(SD$ppl[SD$delta == min(SD$delta)])))
setv("dl.ppl.max", f0(mean(SD$ppl[SD$delta == max(SD$delta)])))
for (d in c(4, DELTA)) setv(sprintf("dl.ppl.d%d", d), f1(mean(SD$ppl[SD$delta == d])))

TS <- sort(unique(ST$T))
for (k in KS) for (t in TS) setv(sprintf("tok.k%d.T%d", k, t), f0(ST$match[ST$k == k & ST$T == t]))
setv("tok.Tmax", max(TS))
p <- ggplot(ST %>% mutate(k = factor(k, levels = KS), T = factor(T, levels = TS)), aes(T, k, fill = match)) +
  geom_tile(colour = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.0f", match), colour = match > 55), size = 3.1, show.legend = FALSE) +
  scale_colour_manual(values = c("TRUE" = "white", "FALSE" = "black")) +
  scale_fill_viridis_c(name = "Match (%)", limits = c(40, 100), option = "D") +
  labs(x = "Generated tokens T", y = "Payload size k (bits)") +
  theme_paper + theme(panel.grid = element_blank())
savefig("tokens_heatmap.pdf", p, 5.2, 3.2)

# =====================================================================
# 6. SMALL-PAYLOAD FAILURES, DEDUPLICATION, AND FALSE POSITIVES
# =====================================================================
dg <- MO$llama
dg$bin <- cut(dg$repeated, c(-Inf, 0.1, 0.2, 0.3, 0.5, Inf), labels = FALSE)
for (k in KS) {
  s <- dg[dg$k == k, ]; f <- s[s$match == 0, ]; ok <- s[s$match == 1, ]
  setv(sprintf("low.fail.k%d", k), nrow(f))
  setv(sprintf("low.dup.fail.k%d", k), f2(median(f$repeated))); setv(sprintf("low.dup.succ.k%d", k), f2(median(ok$repeated)))
  setv(sprintf("low.pe.fail.k%d", k), f3(median(f$flip_rate))); setv(sprintf("low.pe.succ.k%d", k), f3(median(ok$flip_rate)))
  setv(sprintf("low.cov.fail.k%d", k), f0(median(f$min_cover))); setv(sprintf("low.cov.succ.k%d", k), f0(median(ok$min_cover)))
  setv(sprintf("low.rep.fail.k%d", k), f0(median(f$max_repeat))); setv(sprintf("low.rep.succ.k%d", k), f0(median(ok$max_repeat)))
  for (b in 1:5) setv(sprintf("low.bin%d.rate.k%d", b, k), f1(100 * (1 - mean(s$match[s$bin == b]))))
}
fb <- dg %>% mutate(bin = factor(bin, levels = 1:5, labels = c("<=10", "10-20", "20-30", "30-50", ">50"))) %>%
  group_by(k, bin) %>% summarise(fail = 100 * (1 - mean(match)), .groups = "drop")
p <- ggplot(fb, aes(bin, fail, colour = factor(k), group = k)) +
  geom_line(linewidth = 0.7) + geom_point(size = 2) +
  scale_colour_manual(values = PAL, name = "Payload k") +
  labs(x = "Repeated sorted windows in the text (%)", y = "Decoding failures (%)") + theme_paper
savefig("failure_vs_repetition.pdf", p, 4.3, 3.2)

# repetition by what each scheme's favoured set is keyed on (Llama-2-7B)
K_WIN <- "Sorted window (w = 2)"; K_PREV <- "Previous token"; K_POS <- "Previous token and position"
KEYING <- c(mosaic = K_WIN, cyclic = K_PREV, wang = K_PREV, mpac = K_PREV, qu = K_PREV,
            janas = K_POS, cohen_adapted = K_POS)
rs <- REP$llama %>% filter(method %in% names(KEYING))
share <- function(ms) rs$share50[rs$method %in% ms]
prev_m <- names(KEYING)[KEYING == K_PREV]; pos_m <- names(KEYING)[KEYING == K_POS]
setv("rep.mosaic.share50", f1(share("mosaic")))
setv("rep.prev.min", f1(min(share(prev_m)))); setv("rep.prev.max", f1(max(share(prev_m))))
setv("rep.prev.n", WORD[length(prev_m)])
setv("rep.pos.max", f1(max(share(pos_m)))); setv("rep.pos.n", WORD[length(pos_m)])
rs <- rs %>% mutate(Keying = factor(KEYING[method], levels = c(K_WIN, K_PREV, K_POS)),
                    Method = factor(LAB[method], levels = LAB[c("mosaic", prev_m, pos_m)]))
p <- ggplot(rs, aes(Method, share50, fill = Keying)) +
  geom_col(width = 0.7) +
  geom_text(aes(label = sprintf("%.1f", share50)), vjust = -0.4, size = 3) +
  scale_x_discrete(expand = expansion(add = c(1.3, 0.6))) +
  scale_fill_manual(values = setNames(c("#000000", "#4daf4a", "#e41a1c"), c(K_WIN, K_PREV, K_POS)),
                    name = "Favoured set keyed on") +
  expand_limits(y = max(rs$share50) * 1.15) +
  labs(x = NULL, y = "Texts with > 50% repeated windows (%)") +
  theme_paper + theme(axis.text.x = element_text(angle = 30, hjust = 1), legend.justification = "left",
                      plot.margin = margin(4, 8, 4, 22)) +
  guides(fill = guide_legend(ncol = 1, title.position = "top"))
savefig("repetition_by_method.pdf", p, 4.3, 4.2)

# the deployed decoder (one position per distinct (window, token) pair)
# against a decoder that counts every position
for (k in KS) {
  s <- dg[dg$k == k, ]
  setv(sprintf("dd.match.k%d", k), f1(100 * mean(s$match))); setv(sprintf("dd.all.k%d", k), f1(100 * mean(s$match_all)))
  setv(sprintf("dd.recover.k%d", k), sum(s$match_all == 0 & s$match == 1))
  setv(sprintf("dd.break.k%d", k), sum(s$match_all == 1 & s$match == 0))
}
setv("dd.ks", and_list(KS))
writetab(c("\\begin{tabular}{@{}r rr rrr@{}}", "\\toprule",
  "& \\multicolumn{2}{c}{Match (\\%)} & & \\multicolumn{2}{c}{Changed outcomes} \\\\",
  "\\cmidrule(lr){2-3}\\cmidrule(l){5-6}",
  "$k$ & Every position & Distinct & Failures & Recovered & Lost \\\\", "\\midrule",
  vapply(KS, function(k) { s <- dg[dg$k == k, ]
    sprintf("%d & %.1f & %.1f & %d & %d & %d \\\\", k, 100 * mean(s$match_all), 100 * mean(s$match),
            sum(s$match_all == 0), sum(s$match_all == 0 & s$match == 1), sum(s$match_all == 1 & s$match == 0)) }, ""),
  "\\bottomrule", "\\end{tabular}"), "dedup_decoding.tex")

# false positives: unwatermarked generations and human continuations
nd <- do.call(rbind, lapply(TAGS, function(t) cbind(model = t, NU[[t]])))
setv("null.n", big(nrow(nd))); setv("null.fp", sum(nd$p_value < 0.01))
setv("null.minp", p_tex(min(nd$p_value)))
setv("null.all.fp", sum(nd$p_value_all < 0.01)); setv("null.all.minp", p_tex(min(nd$p_value_all)))
ng <- nd %>% group_by(model, source) %>%
  summarise(n = n(), fp = sum(p_value < 0.01), minp = min(p_value), fpa = sum(p_value_all < 0.01),
            minpa = min(p_value_all), .groups = "drop") %>%
  arrange(match(model, TAGS), source)
writetab(c("\\begin{tabular}{@{}ll r rr rr@{}}", "\\toprule",
  "& & & \\multicolumn{2}{c}{Distinct (deployed)} & \\multicolumn{2}{c}{Every position} \\\\",
  "\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
  "Model & Text & $n$ & $p < 0.01$ & min $p$ & $p < 0.01$ & min $p$ \\\\", "\\midrule",
  vapply(seq_len(nrow(ng)), function(i) with(ng[i, ], sprintf("%s & %s & %s & %d & $%s$ & %d & $%s$ \\\\",
    MSHORT[[model]], c(plain_text = "Unwatermarked", reference = "Human")[[source]], big(n), fp,
    p_tex(minp), fpa, p_tex(minpa))), ""),
  "\\bottomrule", "\\end{tabular}"), "null_detection.tex")

# =====================================================================
# 7. NUMBERS QUOTED IN THE TEXT
# =====================================================================
writeLines(c("% Written by analysis/make_paper_assets.R. Do not edit.",
             sprintf("\\expandafter\\def\\csname mw@%s\\endcsname{%s}", names(NUM), unlist(NUM))),
           file.path(TAB, "numbers.tex"))
cat(sprintf("done: %d numbers in numbers.tex\n", length(NUM)))
