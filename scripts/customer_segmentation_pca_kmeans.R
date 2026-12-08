# ==============================================================================
# Credit Card Customer Segmentation using PCA and Clustering
# Author: Stanislau Yauseyenka
# Dataset: Kaggle - Customer Credit Card Data (8,950 records, 18 variables)
# ==============================================================================

# 1. Load Required Libraries ---------------------------------------------------
library(tidyverse)
library(skimr)
library(reshape2)
library(factoextra)
library(cluster)
library(NbClust)
library(mclust)

# Create output directory for plots
if (!dir.exists("images")) dir.create("images")

# 2. Data Loading & Preprocessing ----------------------------------------------
raw_data <- read.csv("Customer_Data.csv")
colnames(raw_data) <- str_to_title(colnames(raw_data))

# Inspect structure, missing values, and duplicates
skim(raw_data)
cat("Duplicate rows:", sum(duplicated(raw_data)), "\n")

df <- raw_data

# Domain-driven imputation: if Payments == 0 and Minimum_payments is NA, set to 0
df <- df %>%
  mutate(
    Minimum_payments = if_else(
      is.na(Minimum_payments) & Payments == 0,
      0,
      Minimum_payments
    )
  )

# Impute remaining NAs (Credit_limit & Minimum_payments) with column means
mean_credit_limit <- mean(df$Credit_limit, na.rm = TRUE)
mean_min_payments <- mean(df$Minimum_payments, na.rm = TRUE)

df <- df %>%
  mutate(
    Credit_limit = if_else(is.na(Credit_limit), mean_credit_limit, Credit_limit),
    Minimum_payments = if_else(is.na(Minimum_payments), mean_min_payments, Minimum_payments)
  )

# Remove non-informative customer ID
df$Cust_id <- NULL
cat("Remaining missing values:", sum(is.na(df)), "\n")

# 3. Exploratory Data Analysis: Correlation Matrix -----------------------------
cormat <- cor(df)

reorder_cormat <- function(mat) {
  dd <- as.dist((1 - mat) / 2)
  hc <- hclust(dd)
  mat[hc$order, hc$order]
}

cormat_ordered <- reorder_cormat(cormat)
cormat_ordered[lower.tri(cormat_ordered)] <- NA
melted_cormat <- melt(cormat_ordered, na.rm = TRUE)

p_corr <- ggplot(melted_cormat, aes(x = Var1, y = Var2, fill = value)) +
  geom_tile(color = "white") +
  scale_fill_distiller(palette = "BuPu", direction = 1, name = "Pearson\nCorrelation") +
  geom_text(
    aes(label = ifelse(value == 1, "", round(value, 2))),
    color = "black", size = 2.5
  ) +
  labs(title = "Correlation Matrix of Credit Card Behavioural Features") +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    axis.text.x = element_text(angle = 45, vjust = 1, size = 8, hjust = 1, face = "bold"),
    axis.text.y = element_text(size = 8, face = "bold"),
    axis.title = element_blank(),
    panel.grid = element_blank()
  ) +
  coord_fixed()

ggsave("images/correlation_matrix.png", p_corr, width = 9, height = 8, dpi = 300, bg = "white")

# 4. Feature Standardisation & PCA ---------------------------------------------
df_scaled <- as.data.frame(scale(df))

pca_res <- prcomp(df_scaled, center = FALSE, scale. = FALSE)
summary(pca_res)

# Inspect eigenvalues and variable loadings for the first 5 PCs
print(round(get_eigenvalue(pca_res), 2))
print(round(pca_res$rotation[, 1:5], 3))

# PCA Variable Contribution Plot (Dim1 vs Dim2)
p_biplot <- fviz_pca_var(
  pca_res,
  axes = c(1, 2),
  col.var = "contrib",
  gradient.cols = c("#00AFBB", "#E7B800", "#FC4E07"),
  repel = TRUE,
  title = "PCA Variable Contributions (PC1 vs PC2)",
  ggtheme = theme_minimal()
) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14))

ggsave("images/pca_biplot.png", p_biplot, width = 8, height = 6, dpi = 300, bg = "white")

# Retain the first 5 Principal Components (~70% cumulative variance, Kaiser > 1)
pca_all <- pca_res$x
pca_5 <- pca_all[, 1:5]

# 5. Exploratory Hierarchical Clustering (Ward's Method) -----------------------
dist_matrix <- dist(pca_5, method = "euclidean")
hc_ward <- hclust(dist_matrix, method = "ward.D2")

# Cut tree at k = 4 for comparison with K-Means
ward_clusters <- cutree(hc_ward, k = 4)

# 6. Optimal Number of Clusters via NbClust (30 Internal Indices) --------------
set.seed(123)
pca_sample <- pca_5[sample(nrow(pca_5), 8000), ]

nbclust_res <- NbClust(
  data = pca_sample,
  distance = "euclidean",
  min.nc = 2,
  max.nc = 10,
  method = "kmeans",
  index = "all"
)

nb_votes <- as.data.frame(table(nbclust_res$Best.nc[1, ]))
colnames(nb_votes) <- c("K", "Indices_Count")
nb_votes$Percentage <- round((nb_votes$Indices_Count / sum(nb_votes$Indices_Count)) * 100, 1)
print(nb_votes)

# 7. Final K-Means Clustering (K = 4) ------------------------------------------
set.seed(123)
kmeans_res <- kmeans(pca_5, centers = 4, nstart = 25)

cat("Cluster sizes:\n")
print(kmeans_res$size)

# Compare Ward's Hierarchical Clustering vs K-Means using Adjusted Rand Index
ari_score <- adjustedRandIndex(ward_clusters, kmeans_res$cluster)
cat("Adjusted Rand Index (Ward vs K-Means):", round(ari_score, 4), "\n")

# Cluster Visualisation projected onto PC1 & PC2
cluster_palette <- c("#F6616A", "#8CB6D3", "#A9D19B", "#B386BF")

p_clusters <- fviz_cluster(
  kmeans_res,
  data = pca_all,
  stand = FALSE,
  geom = "point",
  ellipse.type = "convex",
  palette = cluster_palette,
  ggtheme = theme_classic(),
  main = "K-Means Customer Segments (K = 4) on PC1 & PC2"
) +
  theme(
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
    legend.title = element_text(face = "bold")
  )

ggsave("images/clusters_pca_projection.png", p_clusters, width = 8, height = 6, dpi = 300, bg = "white")

# 8. Cluster Profiling on Original KPIs ----------------------------------------
df_profiled <- df %>%
  mutate(Cluster = factor(kmeans_res$cluster))

cluster_summary <- df_profiled %>%
  group_by(Cluster) %>%
  summarise(
    Customers = n(),
    Balance = mean(Balance, na.rm = TRUE),
    Purchases = mean(Purchases, na.rm = TRUE),
    One_Off_Purchases = mean(One_off_purchases, na.rm = TRUE),
    Installments_Purchases = mean(Installments_purchases, na.rm = TRUE),
    Cash_Advance = mean(Cash_advance, na.rm = TRUE),
    Purchases_Frequency = mean(Purchases_frequency, na.rm = TRUE),
    Credit_Limit = mean(Credit_limit, na.rm = TRUE),
    Payments = mean(Payments, na.rm = TRUE),
    PRC_Full_Payment = mean(Prc_full_payment, na.rm = TRUE)
  ) %>%
  mutate(across(where(is.numeric), ~ round(.x, 2)))

print(as.data.frame(cluster_summary))

# Prepare KPI Bar Chart with Global Portfolio Average Line
kpi_list <- c(
  "balance", "cash_advance", "credit_limit",
  "installments_purchases", "one_off_purchases", "payments",
  "prc_full_payment", "purchases", "purchases_frequency"
)

kpi_long <- cluster_summary %>%
  select(-Customers) %>%
  pivot_longer(cols = -Cluster, names_to = "Variable", values_to = "Mean_Value") %>%
  mutate(Variable_Key = tolower(Variable)) %>%
  filter(Variable_Key %in% kpi_list)

global_means <- df %>%
  rename_with(tolower) %>%
  summarise(across(any_of(kpi_list), mean, na.rm = TRUE)) %>%
  pivot_longer(cols = everything(), names_to = "Variable_Key", values_to = "Global_Mean")

# Join clean labels for facets
kpi_plot_data <- kpi_long %>%
  left_join(global_means, by = "Variable_Key")

p_profiles <- ggplot(kpi_plot_data, aes(x = Cluster, y = Mean_Value, fill = Cluster)) +
  geom_col(color = "black", alpha = 0.85) +
  geom_hline(
    aes(yintercept = Global_Mean),
    linetype = "dashed", color = "black", linewidth = 0.7
  ) +
  facet_wrap(~ Variable, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = cluster_palette) +
  labs(
    title = "Average KPI Profile by Customer Cluster (Dashed Line = Portfolio Mean)",
    x = "Cluster",
    y = "Average Value"
  ) +
  theme_classic() +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
    strip.text = element_text(face = "bold", size = 9),
    strip.background = element_rect(fill = "white", color = "black"),
    legend.position = "none"
  )

ggsave("images/cluster_profiles.png", p_profiles, width = 10, height = 7, dpi = 300, bg = "white")
