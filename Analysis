################################################################################
# XANES Spectroscopy Machine Learning Analysis
# Author: James O'Sullivan
# Description: Multi-method clustering and classification of X-ray Absorption
#              Near Edge Structure (XANES) spectra using PCA, K-means, 
#              hierarchical clustering, Random Forest, and PLS-DA
################################################################################

# Load required libraries ----
library(tidyverse)
library(ggplot2)
library(stats)
library(factoextra)
library(plotly)
library(randomForest)
library(caret)
library(mixOmics)
library(dbscan)

################################################################################
# 1. PCA AND K-MEANS CLUSTERING
################################################################################

# Load and filter data by energy range ----
df <- read.csv("/Users/osullivanj/Downloads/Pr.csv", comment.char = "#")

eV_min <- 5938
eV_max <- 6050

df_filtered <- df |>
  filter(energy >= eV_min & energy <= eV_max)

# Reshape data for PCA ----
df_transposed <- df_filtered |>
  pivot_longer(cols = -energy, names_to = "Sample", values_to = "Absorption") |>
  pivot_wider(names_from = energy, values_from = Absorption)

# Extract metadata from sample names
df_transposed <- df_transposed |>
  mutate(
    Region = str_extract(Sample, "1to1|1to5|undiluted|BG11"),
    Site = str_extract(Sample, "Hotspot|Mid|Low|DyEnriched")
  )

# Perform PCA ----
absorption_data <- df_transposed |>
  select(-Sample, -Region, -Site)

pca_result <- prcomp(absorption_data, center = TRUE, scale. = TRUE)
pca_scores <- as.data.frame(pca_result$x)

# Add metadata back to PCA scores
pca_scores$Sample <- df_transposed$Sample
pca_scores$Site <- df_transposed$Site
pca_scores$Region <- df_transposed$Region

# Visualize PCA with groupings ----
ggplot(pca_scores, aes(x = PC1, y = PC2, color = Site, shape = Region)) +
  geom_point(size = 3) +
  stat_ellipse(aes(group = Site), type = "t", level = 0.95, 
               linetype = 2, linewidth = 0.7) +
  labs(
    title = "PCA of Pr L3-edge XANES Spectra",
    x = "PC1",
    y = "PC2",
    color = "Sample Site",
    shape = "Dilution / Region"
  ) +
  theme_bw() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))

# Determine optimal number of clusters using elbow method ----
wss <- vector()
for (k in 1:10) {
  kmeans_result <- stats::kmeans(pca_scores[, c("PC1", "PC2", "PC3")], 
                                  centers = k, nstart = 10)
  wss[k] <- kmeans_result$tot.withinss
}

plot(1:10, wss, type = "b", pch = 19,
     xlab = "Number of Clusters K",
     ylab = "Total Within-Cluster Sum of Squares",
     main = "Elbow Method for Optimal k")

# K-means clustering with optimal k ----
optimal_k <- 6
set.seed(123)
kmeans_result <- stats::kmeans(pca_scores[, c("PC1", "PC2")], 
                                centers = optimal_k, nstart = 10)
pca_scores$Cluster <- as.factor(kmeans_result$cluster)

# Interactive PCA plot with clusters ----
k <- ggplot(pca_scores, aes(x = PC1, y = PC2, color = Cluster, text = Sample)) +
  geom_point(size = 3, alpha = 0.8) +
  labs(title = "PCA Plot Showing K-means Clusters", x = "PC1", y = "PC2") +
  theme_minimal() +
  scale_color_discrete(name = "Cluster")

ggplotly(k)

# Visualize XANES spectra by cluster ----
df$Cluster <- pca_scores$Cluster

df_long_cluster <- df %>%
  pivot_longer(cols = -c(Sample, Cluster, Site),
               names_to = "energy",
               values_to = "absorption") %>%
  mutate(energy = as.numeric(sub("X", "", energy)))

# Plot spectra faceted by cluster
grouped <- ggplot(df_long_cluster, aes(x = energy, y = absorption, 
                                        group = Sample, text = Site)) +
  geom_line(alpha = 0.25) +
  geom_vline(xintercept = c(6552.5, 6556.7, 6561), 
             linetype = "dotted", alpha = 0.8, linewidth = 0.25) +
  labs(x = "Energy (eV)", y = "Normalised absorption") +
  theme_bw() +
  theme(strip.background = element_rect(colour = "black", fill = "#FFFFFF"),
        panel.grid.major = element_blank(),
        panel.grid.minor = element_blank()) +
  facet_wrap("Cluster")

ggplotly(grouped)

################################################################################
# 2. HIERARCHICAL CLUSTERING
################################################################################

# Perform hierarchical clustering on PCA scores ----
dist_matrix <- dist(pca_scores[, c("PC1", "PC2")])
hclust_result <- hclust(dist_matrix, method = "ward.D2")

# Cut tree into clusters
optimal_clusters <- 6
pca_scores$Cluster_Hierarchical <- cutree(hclust_result, k = optimal_clusters)

# Visualize hierarchical clustering results
h <- ggplot(pca_scores, aes(x = PC1, y = PC2, 
                             color = as.factor(Cluster_Hierarchical), 
                             text = Sample)) +
  geom_point(size = 3, alpha = 0.8) +
  labs(title = "PCA Plot with Hierarchical Clustering", 
       x = "PC1", y = "PC2") +
  theme_minimal() +
  scale_color_discrete(name = "Cluster")

ggplotly(h)

################################################################################
# 3. RANDOM FOREST CLASSIFICATION WITH STANDARDS
################################################################################

# Load standard spectra for training ----
standards_df <- read.csv("/Users/osullivanj/Library/CloudStorage/Box-Box/Postdoc/T1_R3_TotalMn_ME_001_001_001_cust.avg_94.csv")

# Filter and prepare standards data
standards_filtered <- standards_df %>%
  filter(energy >= eV_min & energy <= eV_max)

standards_long <- standards_filtered %>%
  pivot_longer(cols = -energy, names_to = "Sample", values_to = "Absorption")

standards_wide <- standards_long %>%
  pivot_wider(names_from = "energy", values_from = "Absorption")

# Train Random Forest model on PCA scores
set.seed(123)
rf_model <- randomForest(Cluster ~ PC1 + PC2, data = pca_scores, ntree = 500)
print(rf_model)

# Apply PCA transformation to standards
standards_pca_input <- as.data.frame(standards_wide[, -1])
standards_pca_scores <- predict(pca_result, newdata = standards_pca_input)
standards_pca_scores <- as.data.frame(standards_pca_scores)
standards_pca_scores$Sample <- standards_wide$Sample

# Predict clusters for standards
standards_pca_scores$Predicted_Cluster <- predict(rf_model, 
                                                   newdata = standards_pca_scores)
print(standards_pca_scores)

################################################################################
# 4. DBSCAN CLUSTERING
################################################################################

# DBSCAN clustering (density-based) ----
# Note: eps and minPts may need tuning based on your dataset
db_result <- dbscan(pca_scores[, c("PC1", "PC2")], eps = 0.2, minPts = 30)
pca_scores$Cluster_DBSCAN <- as.factor(db_result$cluster)

# Visualize DBSCAN results
p_dbscan <- ggplot(pca_scores, aes(x = PC1, y = PC2, 
                                    color = Cluster_DBSCAN, text = Sample)) +
  geom_point(size = 3, alpha = 0.8) +
  labs(title = "PCA Plot with DBSCAN Clustering", x = "PC1", y = "PC2") +
  theme_minimal() +
  scale_color_discrete(name = "Cluster")

ggplotly(p_dbscan)

################################################################################
# 5. PLS-DA (PARTIAL LEAST SQUARES DISCRIMINANT ANALYSIS)
################################################################################

# Load labeled standards for supervised classification ----
df_plsda <- read.csv("/Users/osullivanj/Library/CloudStorage/Box-Box/Standards.csv")

eV_min_plsda <- 6535.05
eV_max_plsda <- 6589.55

df_plsda <- df_plsda |>
  dplyr::select(Sample, Class, paste0("X", eV_min_plsda):paste0("X", eV_max_plsda))

# Prepare data for PLS-DA
sample_names <- df_plsda$Sample
grouping <- as.factor(df_plsda$Class)
absorption_data <- as.matrix(df_plsda[, 3:ncol(df_plsda)])

# Fit PLS-DA model
plsda_model <- plsda(X = absorption_data, Y = grouping, ncomp = 15, scale = TRUE)

# Check cumulative explained variance
print(cumsum(plsda_model$prop_expl_var$X))

# Visualize PLS-DA results
plotIndiv(plsda_model, comp = c(1, 2), group = grouping,
          ellipse = TRUE, legend = TRUE,
          title = "PLS-DA: Grouping of Mn Standards")

# Model performance evaluation
perf_plsda <- perf(plsda_model, validation = "Mfold", folds = 5, nrepeat = 10)
plot(perf_plsda)

# Predict unknown samples ----
samples_unknown <- read.csv("/Users/osullivanj/Library/CloudStorage/Box-Box/MA_KBS.csv")

samples_unknown <- samples_unknown |>
  dplyr::select(Sample, paste0("X", eV_min_plsda):paste0("X", eV_max_plsda))

samples_abs_matrix <- as.matrix(samples_unknown[, 2:ncol(samples_unknown)])

# Make predictions
prediction <- predict(plsda_model, newdata = samples_abs_matrix)
samples_unknown$Class <- prediction$class$mahalanobis.dist[, 5]

################################################################################
# 6. DERIVATIVE-BASED PLS-DA
################################################################################

# Calculate first-order derivative for feature enhancement ----
calculate_derivative <- function(absorption_spectrum) {
  eV_values <- as.numeric(sub("X", "", colnames(df_plsda)[3:ncol(df_plsda)]))
  diff_spectrum <- diff(absorption_spectrum) / diff(eV_values)
  return(c(NA, diff_spectrum, NA))
}

# Apply derivative transformation
derivative_data <- apply(absorption_data, 1, calculate_derivative)
derivative_data <- t(derivative_data)
colnames(derivative_data) <- paste0("Derivative_", 1:ncol(derivative_data))

# Fit PLS-DA on derivative data
plsda_deriv_model <- plsda(X = derivative_data, Y = grouping, 
                            ncomp = 15, scale = TRUE)

# Visualize derivative-based PLS-DA
plotIndiv(plsda_deriv_model, comp = c(1, 2), group = grouping,
          ellipse = TRUE, legend = TRUE,
          title = "PLS-DA: First-order Derivative Spectra")

################################################################################
# 7. VISUALIZATION FOR PRESENTATIONS
################################################################################

# Example spectrum with key features highlighted ----
example_spec <- read.csv("/Users/osullivanj/Library/CloudStorage/Box-Box/KB_T1_R3_ME_A_001_cust.avg.nor_3.csv")

ggplot(example_spec, aes(x = Energy, y = T1R3A_1)) +
  geom_line(size = 1.25) +
  xlim(6500, 6700) +
  geom_vline(xintercept = 6552.5, linetype = "dotted") +
  labs(
    title = "Mn XANES Spectra from Soil",
    x = "Energy (eV)",
    y = "Relative Absorption"
  ) +
  theme_bw() +
  theme(
    plot.title = element_text(size = 20),
    axis.title = element_text(size = 16)
  )

# Reference standards visualization ----
standards_viz <- read.csv("/Users/osullivanj/Library/CloudStorage/Box-Box/8236_Groutite.txt_3.csv")

# Offset spectra for clarity
standards_viz$Absorption <- with(standards_viz, 
  ifelse(Group == "MnII", Absorption + 1.5,
  ifelse(Group == "MnIII", Absorption + 0.8, Absorption))
)

ggplot(standards_viz, aes(x = Energy, y = Absorption, colour = Group)) +
  geom_line(size = 1.25) +
  xlim(6525, 6650) +
  labs(
    title = "Reference Standards from Literature",
    x = "Energy (eV)",
    y = "Normalised Absorption"
  ) +
  theme_bw() +
  theme(axis.text.y = element_blank()) +
  annotate("text", label = "Mn(II) adsorbed to peat", x = 6610, y = 3) +
  annotate("text", label = "Mn(III) - Groutite", x = 6610, y = 2) +
  annotate("text", label = "Mn(IV) - Birnessite", x = 6610, y = 1.25) +
  scale_color_manual(values = c("#1b9e77", "#d95f02", "#7570b3"))

################################################################################
# END OF SCRIPT
################################################################################
