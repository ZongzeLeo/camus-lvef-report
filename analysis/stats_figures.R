# Statistical analyses and Figures 3–5 from Jessica Toone's Statsv3_corrected.html.
# Run from the repository root with Rscript analysis/stats_figures.R [results_directory].
suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
})
args <- commandArgs(trailingOnly = TRUE)
folder <- if (length(args)) args[[1]] else "results"
figure_dir <- file.path(folder, "figures")
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(523)

# The measurement pipeline already emits one row per native test frame.
dice_long <- read.csv(file.path(folder, "dice.csv")) %>%
  transmute(patient_id, view = factor(view, levels = c("2CH", "4CH")),
            phase = factor(phase, levels = c("ED", "ES")),
            image_quality = quality, dice,
            ef_category = case_when(reference_ef_pct <= 45 ~ "<=45",
                                    reference_ef_pct < 55 ~ "45-55",
                                    TRUE ~ ">=55"))
results <- read.csv(file.path(folder, "measurements.csv")) %>%
  mutate(measurement_status = if_else(lvef_pct < 0, "negative_lvef_retained", "ok"))
stopifnot(nrow(dice_long) == 200, n_distinct(dice_long$patient_id) == 50,
          !anyDuplicated(dice_long[c("patient_id", "view", "phase")]),
          nrow(results) == 2850, all(is.finite(results$lvef_pct)))

save_table <- function(x, name) {
  write.csv(x, file.path(folder, name), row.names = FALSE)
}

# Dice by phase, view, image quality, and reference LVEF.

# Average Dice score across views for each patient and phase
phase_scores <- dice_long %>%
  group_by(patient_id, phase) %>%
  summarise(
    mean_dice = mean(dice, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  pivot_wider(
    names_from = phase,
    values_from = mean_dice
  ) %>%
  drop_na(ED, ES)

# Paired Wilcoxon signed-rank test
phase_test <- wilcox.test(
  phase_scores$ED,
  phase_scores$ES,
  paired = TRUE,
  exact = FALSE
)

# Average Dice score across phases for each patient and view
view_scores <- dice_long %>%
  group_by(patient_id, view) %>%
  summarise(
    mean_dice = mean(dice, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  pivot_wider(
    names_from = view,
    values_from = mean_dice
  ) %>%
  drop_na(`4CH`, `2CH`)

# Paired Wilcoxon signed-rank test
view_test <- wilcox.test(
  view_scores$`4CH`,
  view_scores$`2CH`,
  paired = TRUE,
  exact = FALSE
)

# Extract p-values
p_values <- c(
  phase = phase_test$p.value,
  view = view_test$p.value
)

# Holm correction
adjusted_p <- p.adjust(
  p_values,
  method = "holm"
)

# Combine results
test_results <- data.frame(
  comparison = names(p_values),
  p_value = as.numeric(p_values),
  adjusted_p_value = as.numeric(adjusted_p)
)

# Reshape the four patient-level view/phase measurements into wide format
interaction_scores <- dice_long %>%
  select(patient_id, view, phase, dice) %>%
  pivot_wider(
    names_from = c(view, phase),
    names_glue = "{view}_{phase}",
    values_from = dice
  ) %>%
  drop_na(`2CH_ED`, `2CH_ES`, `4CH_ED`, `4CH_ES`)

# Calculate ED - ES differences within each view
interaction_test <- wilcox.test(
  interaction_scores$`2CH_ED` - interaction_scores$`2CH_ES`,
  interaction_scores$`4CH_ED` - interaction_scores$`4CH_ES`,
  paired = TRUE,
  exact = FALSE
)

quality_plot_data <- dice_long %>%
  group_by(patient_id, view, image_quality) %>%
  summarise(
    mean_frame_dice = mean(dice, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    image_quality = factor(
      image_quality,
      levels = c("Good", "Medium", "Poor")
    )
  )

# Kruskal-Wallis test across image-quality groups
quality_test <- kruskal.test(
  mean_frame_dice ~ image_quality,
  data = quality_plot_data
)

ef_dice_data <- dice_long %>%
  group_by(patient_id, ef_category) %>%
  summarise(
    mean_frame_dice = mean(dice, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    ef_category = factor(
      ef_category,
      levels = c("<=45", "45-55", ">=55")
    )
  )

ef_quality_test <- kruskal.test(
  mean_frame_dice ~ ef_category,
  data = ef_dice_data
)

save_table(test_results, "stats_dice_phase_view.csv")
save_table(data.frame(comparison = "phase by view", n_patients = nrow(interaction_scores),
                      p_value = interaction_test$p.value), "stats_dice_interaction.csv")
save_table(data.frame(factor = c("image quality", "reference LVEF"),
                      unit = c("patient-view", "patient"),
                      n = c(nrow(quality_plot_data), nrow(ef_dice_data)),
                      p_value = c(quality_test$p.value, ef_quality_test$p.value)), "stats_subgroups.csv")

# Figure 3. Patient-level Dice by phase and view.

# Patient-level mean Dice score for each phase, averaged across views
phase_plot_data <- dice_long %>%
  group_by(patient_id, phase) %>%
  summarise(
    mean_dice = mean(dice, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    phase = factor(phase, levels = c("ED", "ES"))
  )

phase_plot <- ggplot(phase_plot_data,
       aes(x = phase, y = mean_dice)) +

  geom_violin(
    aes(fill = phase),
    alpha = 0.4,
    trim = FALSE
  ) +

  geom_jitter(
    aes(colour = patient_id),
    width = 0.08,
    size = 2,
    alpha = 0.8
  ) +

  annotate(
    "text",
    x = 1.5,
    y = max(phase_plot_data$mean_dice, na.rm = TRUE) + 0.03,
    label = paste0(
      "p = ",
      format.pval(phase_test$p.value, digits = 2)
    ),
    size = 4
  ) +

  labs(
    x = "Cardiac Phase",
    y = "Mean Dice Score",
    title = "Dice Score by Cardiac Phase"
  ) +

  theme_classic(base_size = 12) +

  theme(
    legend.position = "none",
    plot.title = element_text(hjust = 0.5)
  )

# Patient-level mean Dice score for each view, averaged across phases
view_plot_data <- dice_long %>%
  group_by(patient_id, view) %>%
  summarise(
    mean_dice = mean(dice, na.rm = TRUE),
    .groups = "drop"
  )

view_plot <- ggplot(view_plot_data,
       aes(x = view, y = mean_dice)) +

  geom_violin(
    aes(fill = view),
    alpha = 0.4,
    trim = FALSE
  ) +

  geom_jitter(
    aes(colour = patient_id),
    width = 0.08,
    size = 2,
    alpha = 0.8
  ) +

  annotate(
    "text",
    x = 1.5,
    y = max(view_plot_data$mean_dice, na.rm = TRUE) + 0.03,
    label = paste0(
      "p = ",
      format.pval(view_test$p.value, digits = 2)
    ),
    size = 4
  ) +

  labs(
    x = "View",
    y = "Mean Dice score",
    title = "Dice Score by Echocardiographic View",
    colour = "Patient"
  ) +

  theme_classic(base_size = 12) +

  theme(
    plot.title = element_text(hjust = 0.5),
    legend.position = "none"
  )

grDevices::pdf(file.path(figure_dir, "fig3_dice.pdf"), width = 10, height = 4.6, useDingbats = FALSE)
grid::grid.newpage()
grid::pushViewport(grid::viewport(layout = grid::grid.layout(1, 2)))
print(phase_plot, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 1))
print(view_plot, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 2))
grDevices::dev.off()

# Figure 4. Geometric comparison on the same expert masks.

control <- results %>%
  filter(
    condition == "expert_control",
    measurement_status %in% c("ok", "negative_lvef_retained"),
    method %in% c("area_length", "camus_disk")
  ) %>%
  mutate(
    method = factor(
      method,
      levels = c("area_length", "camus_disk"),
      labels = c("Area-Length", "Simpson's Biplane")
    )
  )

geometry_plot <- ggplot(control,
       aes(x = method, y = lvef_pct)) +

  # Violin distributions
  geom_violin(
    aes(fill = method),
    alpha = 0.4,
    trim = FALSE
  ) +

  # Individual patient dots
  geom_jitter(
    aes(colour = patient_id),
    width = 0.08,
    size = 2,
    alpha = 0.8
  ) +

  labs(
    x = "Method",
    y = "LVEF (%)",
    title = "LVEF Distribution by Measurement Method"
  ) +

  theme_classic(base_size = 12) +

  theme(
    legend.position = "none",
    plot.title = element_text(hjust = 0.5)
  )

ggsave(file.path(figure_dir, "fig4_expert_geometry.pdf"), geometry_plot, width = 6, height = 4.5)

# Segmentation-induced error using the CAMUS disk method, and geometric method agreement.

compare_masks <- function(method_name) {

  outcomes <- c("edv_ml", "esv_ml", "lvef_pct")

  results_list <- lapply(outcomes, function(outcome) {

    paired <- results %>%
      filter(
        condition %in% c("expert_control", "unet_prediction"),
        method == method_name,
        measurement_status %in% c("ok", "negative_lvef_retained")
      ) %>%
      select(patient_id, condition, all_of(outcome)) %>%
      pivot_wider(
        names_from = condition,
        values_from = all_of(outcome)
      ) %>%
      filter(
        !is.na(expert_control),
        !is.na(unet_prediction)
      )

    test <- wilcox.test(
      paired$unet_prediction,
      paired$expert_control,
      paired = TRUE,
      exact = FALSE
    )

    tibble(
      method = method_name,
      outcome = outcome,
      n = nrow(paired),
      mean_difference = mean(
        paired$unet_prediction - paired$expert_control
      ),
      median_difference = median(
        paired$unet_prediction - paired$expert_control
      ),
      p_value = test$p.value
    )
  })

  bind_rows(results_list) %>%
    mutate(p_adjusted = p.adjust(p_value, method = "holm"))
}

# Simpson biplane
simpson_mask_results <- compare_masks("camus_disk")

save_table(simpson_mask_results, "stats_segmentation.csv")

control <- results %>%
  filter(
    condition == "expert_control",
    method %in% c("area_length", "camus_disk"),
    measurement_status %in% c("ok", "negative_lvef_retained")
  ) %>%
  select(patient_id, method, edv_ml, esv_ml, lvef_pct)

compare_methods <- function(outcome) {

  wide <- control %>%
    select(patient_id, method, all_of(outcome)) %>%
    pivot_wider(
      names_from = method,
      values_from = all_of(outcome)
    ) %>%
    drop_na(area_length, camus_disk)

  test <- wilcox.test(
    wide$area_length,
    wide$camus_disk,
    paired = TRUE,
    exact = FALSE
  )

  tibble(
    outcome = outcome,
    n = nrow(wide),
    mean_difference = mean(wide$area_length - wide$camus_disk),
    median_difference = median(wide$area_length - wide$camus_disk),
    p_value = test$p.value
  )
}

method_results <- bind_rows(
  compare_methods("edv_ml"),
  compare_methods("esv_ml"),
  compare_methods("lvef_pct")
) %>%
  mutate(
    p_adjusted = p.adjust(p_value, method = "holm")
  )

save_table(method_results, "stats_expert_geometry.csv")

# Figure 5. Absolute LVEF response to a contour edit, relative to its own expert control.

baseline <- results %>%
  filter(
    condition == "expert_control",
    measurement_status %in% c("ok", "negative_lvef_retained")
  ) %>%
  select(
    patient_id,
    method,
    edv_ml,
    esv_ml,
    lvef_pct
  ) %>%
  rename(
    edv_control = edv_ml,
    esv_control = esv_ml,
    lvef_control = lvef_pct
  )

perturbation_data <- results %>%
  filter(
    condition %in% c(
      "apical_cut_5mm",
      "basal_inward_10mm",
      "basal_outward_10mm"
    ),
    measurement_status %in% c("ok", "negative_lvef_retained")
  ) %>%
  left_join(
    baseline,
    by = c("patient_id", "method")
  ) %>%
  mutate(
    edv_change = edv_ml - edv_control,
    esv_change = esv_ml - esv_control,
    lvef_change = lvef_pct - lvef_control
  )


compare_error_sensitivity <- function(data, outcome) {

  patient_response <- data %>%
    group_by(patient_id, condition, method) %>%
    summarise(
      mean_absolute_change = mean(abs(.data[[outcome]]), na.rm = TRUE),
      .groups = "drop"
    )

  response_wide <- patient_response %>%
    filter(method %in% c("area_length", "camus_disk")) %>%
    pivot_wider(
      names_from = method,
      values_from = mean_absolute_change
    ) %>%
    filter(
      !is.na(area_length),
      !is.na(camus_disk)
    )

  response_wide %>%
    group_by(condition) %>%
    summarise(
      n = n(),
      mean_difference = mean(area_length - camus_disk),
      median_difference = median(area_length - camus_disk),
      p_value = wilcox.test(
        area_length,
        camus_disk,
        paired = TRUE,
        exact = FALSE
      )$p.value,
      .groups = "drop"
    ) %>%
    mutate(
      outcome = outcome,
      p_adjusted = p.adjust(p_value, method = "holm")
    )
}

# Average the view/phase edits within each patient before pairing the methods.
# ED and ES subsets follow the corresponding phase-specific blocks of the source.
perturbation_data_ED <- filter(perturbation_data, edited_phases == "ED")
perturbation_data_ES <- filter(perturbation_data, edited_phases == "ES")
sensitivity <- bind_rows(
  compare_error_sensitivity(perturbation_data, "lvef_change"),
  compare_error_sensitivity(perturbation_data_ED, "lvef_change"),
  compare_error_sensitivity(perturbation_data_ES, "lvef_change"),
  compare_error_sensitivity(filter(perturbation_data, edited_phases == "both"), "lvef_change"),
  .id = "scope"
) %>% mutate(scope = c("all", "ED", "ES", "both")[as.integer(scope)])
save_table(sensitivity, "stats_sensitivity.csv")

lvef_plot_data <- bind_rows(
  perturbation_data_ED %>%
    mutate(phase = "ED-only"),

  perturbation_data_ES %>%
    mutate(phase = "ES-only"),

  perturbation_data %>%
    filter(edited_phases == "both") %>%
    mutate(phase = "ED + ES")
) %>%
  mutate(
    method = recode(
      method,
      "area_length" = "Area-Length",
      "camus_disk" = "Simpson's Biplane"
    ),
    condition = recode(
      condition,
      "apical_cut_5mm" = "Apical cut 5 mm",
      "basal_inward_10mm" = "Basal inward 10 mm",
      "basal_outward_10mm" = "Basal outward 10 mm"
    ),
    phase = factor(
      phase,
      levels = c("ED-only", "ES-only", "ED + ES")
    )
  )

sensitivity_plot <- ggplot(
  lvef_plot_data,
  aes(
    x = condition,
    y = abs(lvef_change),
    fill = method
  )
) +
  geom_boxplot(
    position = position_dodge(width = 0.8),
    alpha = 0.5,
    outlier.shape = NA
  ) +
  geom_point(
    aes(colour = method),
    position = position_jitterdodge(
      jitter.width = 0.12,
      dodge.width = 0.8
    ),
    alpha = 0.7,
    size = 2
  ) +
  facet_wrap(~ phase, nrow = 1) +
  labs(
    title = "LVEF Sensitivity to Geometric Perturbations",
    x = "Perturbation",
    y = "Absolute LVEF change (percentage points)",
    fill = "Method",
    colour = "Method"
  ) +
  theme_classic(base_size = 12) +
  theme(
    axis.text.x = element_text(
      angle = 25,
      hjust = 1
    ),
    legend.position = "bottom"
  )

ggsave(file.path(figure_dir, "fig5_contour_sensitivity.pdf"), sensitivity_plot, width = 12, height = 5)
