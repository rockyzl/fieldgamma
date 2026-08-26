args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: Rscript scripts/verify_results.R RUN_DIR OUTPUT_DIR")
}

run_dir <- normalizePath(args[[1]], mustWork = TRUE)
output_dir <- args[[2]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(jsonlite)
})

metrics <- read.csv(file.path(run_dir, "metrics.csv"), stringsAsFactors = FALSE)
predictions <- read.csv(
  gzfile(file.path(run_dir, "predictions.csv.gz")),
  stringsAsFactors = FALSE,
  check.names = FALSE
)
known_classes <- sub("^p_", "", grep("^p_", names(predictions), value = TRUE))
unknown_label <- "__unknown__"
tolerance <- 1e-12

macro_f1 <- function(truth, predicted, labels) {
  per_class <- vapply(labels, function(label) {
    tp <- sum(truth == label & predicted == label)
    fp <- sum(truth != label & predicted == label)
    fn <- sum(truth == label & predicted != label)
    denominator <- (2 * tp) + fp + fn
    if (denominator == 0) 0 else (2 * tp) / denominator
  }, numeric(1))
  mean(per_class)
}

crosscheck_rows <- vector("list", nrow(metrics))
for (index in seq_len(nrow(metrics))) {
  candidate <- metrics[index, ]
  selected <- predictions[
    predictions$seed == candidate$seed &
      predictions$budget_per_class == candidate$budget_per_class &
      predictions$model == candidate$model,
  ]
  id <- selected[selected$split == "test_id", ]
  shifted <- selected[selected$split == "test_shifted", ]
  background <- selected[selected$split == "test_background", ]
  ood <- selected[selected$split == "test_ood", ]

  values <- data.frame(
    seed = candidate$seed,
    budget_per_class = candidate$budget_per_class,
    model = candidate$model,
    python_id_macro_f1 = candidate$id_macro_f1,
    r_id_macro_f1 = macro_f1(id$true_label, id$predicted_label, known_classes),
    python_shifted_macro_f1 = candidate$shifted_macro_f1,
    r_shifted_macro_f1 = macro_f1(
      shifted$true_label, shifted$predicted_label, known_classes
    ),
    python_background_false_alarm_rate = candidate$background_false_alarm_rate,
    r_background_false_alarm_rate = mean(background$predicted_label != unknown_label),
    python_ood_unknown_rejection_rate = candidate$ood_unknown_rejection_rate,
    r_ood_unknown_rejection_rate = mean(ood$predicted_label == unknown_label)
  )
  values$max_abs_difference <- max(abs(c(
    values$python_id_macro_f1 - values$r_id_macro_f1,
    values$python_shifted_macro_f1 - values$r_shifted_macro_f1,
    values$python_background_false_alarm_rate - values$r_background_false_alarm_rate,
    values$python_ood_unknown_rejection_rate - values$r_ood_unknown_rejection_rate
  )))
  values$pass <- values$max_abs_difference <= tolerance
  crosscheck_rows[[index]] <- values
}
crosschecks <- do.call(rbind, crosscheck_rows)
write.csv(crosschecks, file.path(output_dir, "metric-crosscheck.csv"), row.names = FALSE)

stratified_resample <- function(frame, strata_columns) {
  strata <- interaction(frame[, strata_columns, drop = FALSE], drop = TRUE)
  indices <- split(seq_len(nrow(frame)), strata)
  sampled <- unlist(lapply(indices, function(group) {
    sample(group, length(group), replace = TRUE)
  }), use.names = FALSE)
  frame[sampled, , drop = FALSE]
}

bootstrap_interval <- function(frame, statistic, strata_columns, reps = 500) {
  values <- replicate(reps, {
    sampled <- stratified_resample(frame, strata_columns)
    statistic(sampled)
  })
  c(
    estimate = statistic(frame),
    lower_95 = unname(quantile(values, 0.025, type = 8)),
    upper_95 = unname(quantile(values, 0.975, type = 8))
  )
}

set.seed(20260825)
maximum_budget <- max(predictions$budget_per_class)
model_names <- sort(unique(predictions$model))
bootstrap_rows <- list()
row_index <- 1
for (model_name in model_names) {
  selected <- predictions[
    predictions$model == model_name &
      predictions$budget_per_class == maximum_budget,
  ]
  shifted <- selected[selected$split == "test_shifted", ]
  background <- selected[selected$split == "test_background", ]
  ood <- selected[selected$split == "test_ood", ]
  intervals <- list(
    shifted_macro_f1 = bootstrap_interval(
      shifted,
      function(frame) macro_f1(frame$true_label, frame$predicted_label, known_classes),
      c("seed", "true_label")
    ),
    shifted_probability_of_detection = bootstrap_interval(
      shifted,
      function(frame) mean(frame$predicted_label != unknown_label),
      c("seed", "true_label")
    ),
    background_false_alarm_rate = bootstrap_interval(
      background,
      function(frame) mean(frame$predicted_label != unknown_label),
      c("seed")
    ),
    ood_unknown_rejection_rate = bootstrap_interval(
      ood,
      function(frame) mean(frame$predicted_label == unknown_label),
      c("seed", "true_label")
    )
  )
  for (metric_name in names(intervals)) {
    interval <- intervals[[metric_name]]
    bootstrap_rows[[row_index]] <- data.frame(
      model = model_name,
      budget_per_class = maximum_budget,
      metric = metric_name,
      estimate = interval[["estimate"]],
      lower_95 = interval[["lower_95"]],
      upper_95 = interval[["upper_95"]],
      resamples = 500,
      interpretation = "descriptive synthetic-spectrum bootstrap; not field uncertainty"
    )
    row_index <- row_index + 1
  }
}
bootstrap <- do.call(rbind, bootstrap_rows)
write.csv(bootstrap, file.path(output_dir, "bootstrap-summary.csv"), row.names = FALSE)

# Count data are identical across model rows. Use one predeclared model/budget
# slice to avoid duplicating events, then compare gross shifted-source and
# background-only event rates with an exact Poisson rate-ratio interval.
count_slice <- predictions[
  predictions$model == "poisson_template" &
    predictions$budget_per_class == maximum_budget &
    predictions$split %in% c("test_shifted", "test_background"),
]
source <- count_slice[count_slice$split == "test_shifted", ]
background <- count_slice[count_slice$split == "test_background", ]
rate_test <- poisson.test(
  c(round(sum(source$total_counts)), round(sum(background$total_counts))),
  T = c(sum(source$live_time_seconds), sum(background$live_time_seconds)),
  conf.level = 0.95
)
observed_rate_ratio <-
  (sum(source$total_counts) / sum(source$live_time_seconds)) /
  (sum(background$total_counts) / sum(background$live_time_seconds))
rate_ratio <- data.frame(
  comparison = "gross shifted-source rate / background-only rate",
  source_events = round(sum(source$total_counts)),
  source_exposure_seconds = sum(source$live_time_seconds),
  background_events = round(sum(background$total_counts)),
  background_exposure_seconds = sum(background$live_time_seconds),
  rate_ratio = observed_rate_ratio,
  lower_95 = unname(rate_test$conf.int[[1]]),
  upper_95 = unname(rate_test$conf.int[[2]]),
  boundary = "descriptive synthetic gross-count comparison; not source activity inference"
)
write.csv(rate_ratio, file.path(output_dir, "poisson-rate-ratio.csv"), row.names = FALSE)

summary <- list(
  schema = "fieldgamma.r-crosscheck.v1",
  run_id = basename(run_dir),
  created_at = format(Sys.time(), tz = "UTC", usetz = TRUE),
  r_version = R.version.string,
  prediction_rows = nrow(predictions),
  candidates_checked = nrow(crosschecks),
  tolerance = tolerance,
  maximum_absolute_difference = max(crosschecks$max_abs_difference),
  all_metric_crosschecks_pass = all(crosschecks$pass),
  bootstrap_resamples = 500,
  bootstrap_boundary = "descriptive synthetic-spectrum intervals; not field uncertainty",
  poisson_rate_ratio = as.list(rate_ratio[1, ]),
  scientific_result = FALSE,
  publication_ready = all(crosschecks$pass)
)
write_json(
  summary,
  file.path(output_dir, "r-crosscheck-summary.json"),
  pretty = TRUE,
  auto_unbox = TRUE,
  digits = 16
)

if (!summary$all_metric_crosschecks_pass) {
  stop("R/Python metric cross-check exceeded the frozen tolerance")
}

message(sprintf(
  "PASS: %d candidates, %d prediction rows, max |difference| %.3g",
  nrow(crosschecks), nrow(predictions), max(crosschecks$max_abs_difference)
))
