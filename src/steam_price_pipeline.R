# Steam price prediction ----------------------------------------------
#
# All the code for the report. Section numbers are the same as in the
# text, so 2.2 here is 2.2 there.
#
# Input:  train.csv and test.csv in the working directory
# Output: output/ (figures 1-4, feature_counts.csv, key_numbers.csv),
#         model_cache/ (tuning results), predictions_*.csv,
#         rmse_comparison.csv, tuning_summary.csv
#
# Restart R first (Ctrl+Shift+F10), then run the whole file: rm(list =
# ls()) only deletes objects, not packages, and a still loaded MASS
# hides dplyr::select(). First run 1.5-2 hours, after that a few
# minutes because of model_cache/.

rm(list = ls())
graphics.off()


# 0  Settings and packages --------------------------------------------

# What the models should learn.
#   FALSE: the price in USD
#   TRUE : log(price), converted back with exp() times a correction
#          factor (Duan smearing), because exp() alone is too low
# RMSE is in USD either way, so the two are comparable. We tried it:
# XGBoost gets 4.77 with price, 5.00 with log(price), so price wins.
# With TRUE every output file gets "_log" in the name.
use_log_target <- FALSE

# Quick test on 8,000 rows with small grids, just to see whether the
# script runs through. Only Section 2 gets smaller, Section 1 still uses
# every game.
quick_run <- FALSE

# save the tuning results and reuse them next time
use_cache <- TRUE


## Packages -----------------------------------------------------------
# tidymodels is loaded later on purpose, in Section 2: it overwrites
# functions we need here (recipes::fixed hides stringr::fixed, for one).
library(tidyverse)   # dplyr, readr, stringr, tidyr, purrr, tibble
library(lubridate)
library(patchwork)   # for the figures with two panels


conflicted::conflicts_prefer(
  base::as.matrix,
  dplyr::filter,
  dplyr::lag,
  dplyr::select
)


# 1  Overview and data preparation ------------------------------------
#
# This section builds:
#   train_model  features + price + log_price, one row per game
#   test_model   the same features + ID, for the submission
#   fold_id      which fold a training game is in, reused in Section 2
#
# Rule: everything we read off the data (counts, thresholds, encodings)
# comes from the training set only. That is what `ref` is for.


## 1.1  Read the raw data ---------------------------------------------
getwd()   # train.csv and test.csv have to be in here

training_data_raw <- readr::read_csv("train.csv", show_col_types = FALSE)
test_data_raw     <- readr::read_csv("test.csv",  show_col_types = FALSE)


## 1.2  Feature wrangling ---------------------------------------------

### Helpers for the comma-separated list columns ----------------------
# genres, categories, tags and the two language columns all have the
# same format, so the same four functions work for all of them.

# "a,b, c" -> c("a", "b", "c"); empty entries and duplicates are dropped
split_items <- function(x) {
  lapply(strsplit(x, ",", fixed = TRUE), function(v) {
    v <- trimws(v)
    unique(v[!is.na(v) & v != ""])
  })
}

# how often each entry occurs, most frequent first
item_counts <- function(x) {
  v   <- unlist(split_items(x[!is.na(x)]))
  tab <- table(v)
  tab[order(-as.integer(tab), names(tab))]
}

# entries per game; NA and empty count as 0
count_items <- function(x) {
  n <- lengths(split_items(x))
  n[is.na(x)] <- 0L
  as.integer(n)
}

# the language columns come as a Python list with BBCode in it:
# "['English[b][/b]', 'German (text only)']" -> "English, German"
clean_lang_list <- function(x) {
  x <- gsub("^\\[|\\]$", "", x)              # outer square brackets
  x <- gsub("\\[/?b\\]", "", x)              # BBCode leftovers [b] [/b]
  x <- gsub("\\\\r\\\\n|\r\n|\n", ",", x)    # line breaks, also as literal text
  x <- gsub("\\s*\\([^)]*\\)", "", x)        # additions such as "(text only)"
  gsub("[\"';#]", "", x)                     # quotes, ; and #
}

# one 0/1 column per entry in `keep`; add_other collects everything else
make_multi_hot <- function(x, keep, prefix, add_other = FALSE) {
  lst  <- split_items(x)
  idx  <- rep(seq_along(lst), lengths(lst))
  vals <- unlist(lst)
  col  <- match(vals, keep)
  ok   <- !is.na(col)
  
  mat <- matrix(0L, nrow = length(x), ncol = length(keep))
  mat[cbind(idx[ok], col[ok])] <- 1L
  colnames(mat) <- make.unique(
    paste0(prefix, "_", gsub("^_|_$", "", gsub("[^A-Za-z0-9]+", "_", keep)))
  )
  out <- as.data.frame(mat)
  
  if (add_other) {
    other <- integer(length(x))
    other[unique(idx[!ok])] <- 1L
    out[[paste0(prefix, "_other")]] <- other
  }
  out
}


### clean_data(): raw columns -> features ------------------------------
#   df          the data we clean (train or test)
#   ref         where the rules come from (always train)
#   count_pool  train + test, only for counting the games per publisher
#               or developer. That needs no price, so test may be in.
#   n_tags_keep how many tag dummies we keep
#
# The blocks below are the variable groups from report 1.2, same order.
clean_data <- function(df, ref, count_pool, n_tags_keep = 150) {
  
  #### Reviews ----
  # share of positive reviews, pulled towards the overall share, so a
  # game with three reviews does not end up at exactly 100 per cent
  p_global <- sum(ref$positive, na.rm = TRUE) /
    sum(ref$positive + ref$negative, na.rm = TRUE)
  k_shrink <- 10   # weight of the pseudo-reviews
  
  df <- df %>%
    mutate(
      sum_reviews           = positive + negative,
      sum_reviews_log       = log1p(sum_reviews),
      positive_log          = log1p(positive),
      negative_log          = log1p(negative),
      ratio_positive_smooth = (positive + k_shrink * p_global) /
        (sum_reviews + k_shrink),
      has_reviews           = as.integer(sum_reviews > 0)
    )
  
  #### Counts: playtime, achievements, DLC, peak users ----
  # these all have a few very large values -> log(1 + x). Where there
  # are many zeros and the zero means something, we add a dummy.
  df <- df %>%
    mutate(
      achievements_log               = log1p(achievements),
      recommendations_log            = log1p(recommendations),
      average_playtime_forever_log   = log1p(average_playtime_forever),
      median_playtime_forever_log    = log1p(median_playtime_forever),
      average_playtime_two_weeks_log = log1p(average_playtime_two_weeks),
      median_playtime_two_weeks_log  = log1p(median_playtime_two_weeks),
      playtime_two_weeks_dummy       = as.integer(average_playtime_two_weeks > 0 |
                                                    median_playtime_two_weeks > 0),
      peak_ccu_log                   = log1p(peak_ccu),
      peak_ccu_zero                  = as.integer(peak_ccu == 0),
      dlc_count_log                  = log1p(dlc_count),
      has_dlc                        = as.integer(dlc_count > 0)
    )
  
  #### Developers and publishers, the part that uses no price ----
  # how many other games the same publisher / developer has in train
  # and test. Every game counts itself, so we subtract 1.
  publisher_counts <- count_pool %>%
    dplyr::filter(!is.na(publishers)) %>%
    count(publishers, name = "publisher_n_games")
  developer_counts <- count_pool %>%
    dplyr::filter(!is.na(developers)) %>%
    count(developers, name = "developer_n_games")
  
  df <- df %>%
    left_join(publisher_counts, by = "publishers") %>%
    left_join(developer_counts, by = "developers") %>%
    mutate(
      publisher_n_games     = coalesce(publisher_n_games - 1L, 0L),
      developer_n_games     = coalesce(developer_n_games - 1L, 0L),
      publisher_n_games_log = log1p(publisher_n_games),
      developer_n_games_log = log1p(developer_n_games),
      publisher_missing     = as.integer(is.na(publishers)),
      developer_missing     = as.integer(is.na(developers)),
      developer_over10      = as.integer(developer_n_games > 10),
      self_published        = coalesce(as.integer(publishers == developers), 0L)
    )
  
  #### Content labels: genres ----
  # one column per genre that at least 100 games in train have
  genre_tab  <- item_counts(ref$genres)
  genre_keep <- names(genre_tab)[as.integer(genre_tab) >= 100]
  
  df <- bind_cols(df, make_multi_hot(df$genres, genre_keep, "genre", add_other = TRUE))
  df <- df %>% mutate(n_genres = count_items(genres))
  
  #### Content labels: categories ----
  # at least 1,000 games, minus three that nearly every game has
  cat_tab  <- item_counts(ref$categories)
  cat_drop <- c("Family Sharing", "Single-player", "Steam Achievements")
  cat_keep <- setdiff(names(cat_tab)[as.integer(cat_tab) >= 1000], cat_drop)
  
  df <- bind_cols(df, make_multi_hot(df$categories, cat_keep, "cat"))
  df <- df %>% mutate(n_categories = count_items(categories))
  
  #### Content labels: tags ----
  # many of the most frequent tags are just repeats of genre and
  # category names, so we drop those first and then take the top n
  norm      <- function(x) tolower(gsub("[^A-Za-z0-9]", "", x))
  tag_tab   <- item_counts(ref$tags)
  dup_names <- norm(c(names(genre_tab), names(cat_tab)))
  tag_cand  <- names(tag_tab)[!(norm(names(tag_tab)) %in% dup_names)]
  tag_keep  <- head(tag_cand, n_tags_keep)
  
  df <- bind_cols(df, make_multi_hot(df$tags, tag_keep, "tag"))
  df <- df %>%
    mutate(
      n_tags       = count_items(tags),
      tags_missing = as.integer(is.na(tags))
    )
  
  #### Release date ----
  # the models use the age, not the date. Day 0 is the newest game in
  # the training set.
  newest_release <- max(mdy(ref$release_date, locale = "C"), na.rm = TRUE)
  
  df <- df %>%
    mutate(
      release_date_formated = mdy(release_date, locale = "C"),
      age_days              = as.numeric(newest_release - release_date_formated),
      age_days_log          = log1p(pmax(age_days, 0)),
      release_year          = year(release_date_formated),
      release_month         = month(release_date_formated)
    )
  
  #### Reach: estimated owners ----
  # the column is a range, so we take the middle of it (geometric,
  # because of the log scale). Above two million we pool the classes.
  owners_top <- c("2000000 - 5000000", "5000000 - 10000000", "10000000 - 20000000",
                  "20000000 - 50000000", "50000000 - 100000000")
  owners_top_mid <- c(sqrt(2e6 * 5e6), sqrt(5e6 * 1e7), sqrt(1e7 * 2e7),
                      sqrt(2e7 * 5e7), sqrt(5e7 * 1e8))
  
  # middle of the pooled class, weighted by how often each one occurs
  n_top   <- table(factor(ref$estimated_owners, levels = owners_top))
  mid_top <- if (sum(n_top) > 0) {
    exp(weighted.mean(log(owners_top_mid), n_top))
  } else {
    exp(mean(log(owners_top_mid)))
  }
  
  owners_mid_lookup <- c(
    "0 - 0"             = NA_real_,
    "0 - 20000"         = sqrt(1e4 * 2e4),
    "20000 - 50000"     = sqrt(2e4 * 5e4),
    "50000 - 100000"    = sqrt(5e4 * 1e5),
    "100000 - 200000"   = sqrt(1e5 * 2e5),
    "200000 - 500000"   = sqrt(2e5 * 5e5),
    "500000 - 1000000"  = sqrt(5e5 * 1e6),
    "1000000 - 2000000" = sqrt(1e6 * 2e6),
    "2000000+"          = mid_top
  )
  
  df <- df %>%
    mutate(
      estimated_owners_f = if_else(estimated_owners %in% owners_top,
                                   "2000000+", estimated_owners),
      owners_mid  = unname(owners_mid_lookup[estimated_owners_f]),
      owners_zero = as.integer(estimated_owners == "0 - 0"),
      # "0 - 0" becomes 0, not NA; owners_zero carries that info
      owners_log  = coalesce(log(owners_mid), 0),
      # reviews and recommendations per owner (0 when owners_zero = 1)
      reviews_per_owner_log = if_else(owners_zero == 1L, 0,
                                      log1p(sum_reviews) - log(owners_mid)),
      recs_per_owner_log    = if_else(owners_zero == 1L, 0,
                                      log1p(recommendations) - log(owners_mid))
    )
  
  #### Age rating ----
  # 98.8% of the games have 0 here, so one dummy is enough
  df <- df %>% mutate(age_restricted = as.integer(required_age > 0))
  
  #### Languages ----
  # About 1,350 games tick (almost) all ~100 Steam languages and are a
  # lot cheaper. The rare languages appear almost only there, so they
  # get no dummy; we only take the main ones and catch the rest with
  # lang_all / audio_all.
  min_games_lang  <- 2000   # minimum number of games for a language dummy
  min_games_audio <- 1000   # the same for audio languages
  all_lang_cutoff <- 50     # from this many languages on: "all ticked"
  
  df <- df %>%
    mutate(
      supported_languages  = clean_lang_list(supported_languages),
      full_audio_languages = clean_lang_list(full_audio_languages)
    )
  ref <- ref %>%
    mutate(
      supported_languages  = clean_lang_list(supported_languages),
      full_audio_languages = clean_lang_list(full_audio_languages)
    )
  
  # English gets its own dummy: 4% of the games have no English
  lang_tab  <- item_counts(ref$supported_languages)
  lang_keep <- names(lang_tab)[as.integer(lang_tab) >= min_games_lang]
  
  df <- bind_cols(df, make_multi_hot(df$supported_languages, lang_keep, "lang",
                                     add_other = TRUE))
  
  # the ten languages a translated game usually comes with
  std_pack <- c("Simplified Chinese", "German", "Japanese", "French",
                "Russian", "Spanish - Spain", "Italian", "Korean",
                "Portuguese - Brazil", "Traditional Chinese")
  n_std <- vapply(split_items(df$supported_languages),
                  function(v) sum(v %in% std_pack), integer(1))
  
  df <- df %>%
    mutate(
      n_languages    = count_items(supported_languages),
      lang_all       = as.integer(n_languages >= all_lang_cutoff),
      std_pack_share = n_std / length(std_pack)
    )
  
  # same thing for full audio; audio_share needs n_languages from above
  audio_tab  <- item_counts(ref$full_audio_languages)
  audio_keep <- names(audio_tab)[as.integer(audio_tab) >= min_games_audio]
  
  df <- bind_cols(df, make_multi_hot(df$full_audio_languages, audio_keep, "audio",
                                     add_other = TRUE))
  
  df <- df %>%
    mutate(
      n_audio_languages = count_items(full_audio_languages),
      audio_all         = as.integer(n_audio_languages >= all_lang_cutoff),
      audio_share       = if_else(n_languages > 0,
                                  pmin(n_audio_languages / n_languages, 1), 0)
    )
  
  #### Platforms ----
  df <- df %>%
    mutate(
      windows_dummy   = coalesce(as.integer(as.logical(windows)), 0L),
      mac_dummy       = coalesce(as.integer(as.logical(mac)),     0L),
      linux_dummy     = coalesce(as.integer(as.logical(linux)),   0L),
      mac_linux_dummy = mac_dummy * linux_dummy,
      n_platforms     = windows_dummy + mac_dummy + linux_dummy
    )
  
  #### Scores: Metacritic ----
  # the scale goes from 1 to 100, so a 0 means there is no score
  df <- df %>% mutate(metacritic_dummy = as.integer(metacritic_score > 0))
  
  #### The game's name ----
  # the only free text; we use dummies for frequent words, not the text
  nm    <- coalesce(df$name, "")
  nm_lc <- tolower(nm)
  has   <- function(pattern, x = nm_lc) as.integer(str_detect(x, pattern))
  
  df <- df %>%
    mutate(
      name_len        = nchar(nm),
      name_words      = str_count(nm, "\\S+"),
      name_colon      = has(":"),                       # subtitle
      name_non_ascii  = has("[^\\x01-\\x7F]", nm),      # e.g. Asian titles
      name_sequel     = has("\\b(2|3|4|5|ii|iii|iv)\\b\\s*(:|$)"),
      name_edition    = has("\\bedition\\b"),
      name_deluxe     = has("deluxe"),
      name_definitive = has("\\b(definitive|complete|goty|game of the year)\\b"),
      name_remaster   = has("remaster"),
      name_collection = has("collection|bundle|\\bpack\\b"),
      name_vr         = has("\\bVR\\b", nm),             # case-sensitive
      name_simulator  = has("simulator"),
      name_puzzle     = has("puzzle"),
      name_idle       = has("idle|clicker"),
      name_anime      = has("anime"),
      name_adult      = has("hentai|sex|nsfw|waifu|girls")
    )
  
  df
}


### Out-of-fold target encoding for developers and publishers ----------
#
# Three further statistics per ID (extended_cols), shrunk the same way:
#   te_<col>_raw  mean price in USD
#   te_<col>_sd   spread of the log prices, so one price point or many
#   te_<col>_max  dearest other game (log), overall mean if there is none
# Encoding the genre combination or the first tag was tried as well and
# changed nothing, so it is not in here.

# m can also be read off the data (empirical Bayes): variance inside
# the groups over variance between them. Turn it on with
# add_target_encoding(..., m = "auto"). Here it gives 0.7 and the RMSE
# does not move (4.708 vs 4.709 USD), so we keep the simpler m = 10.
eb_k <- function(keys, y) {
  st <- tibble(key = keys, y = y) %>%
    dplyr::filter(!is.na(key)) %>%
    group_by(key) %>%
    summarise(n = n(), mean = mean(y), var = var(y), .groups = "drop")
  multi     <- dplyr::filter(st, n > 1)
  s2_within <- sum((multi$n - 1) * multi$var) / sum(multi$n - 1)
  tau2      <- max(var(st$mean) - s2_within * mean(1 / st$n), 1e-6)
  s2_within / tau2
}

add_target_encoding <- function(train, test,
                                cols = c("developers", "publishers"),
                                extended_cols = c("developers", "publishers"),
                                m = 10, n_folds = 5, seed = 42) {
  set.seed(seed)
  fold_id <- sample(rep(seq_len(n_folds), length.out = nrow(train)))
  y <- log(train$price)
  p <- train$price
  
  # the statistics per group: learned on (keys_fit, y_fit, p_fit) and
  # handed to the rows in keys_apply
  encode <- function(keys_fit, y_fit, p_fit, keys_apply) {
    k      <- if (identical(m, "auto")) eb_k(keys_fit, y_fit) else m
    mu     <- mean(y_fit)       # overall mean of log(price)
    mu_raw <- mean(p_fit)       # overall mean of price
    var_g  <- var(y_fit)        # overall variance of log(price)
    stats <- tibble(key = keys_fit, y = y_fit, p = p_fit) %>%
      dplyr::filter(!is.na(key)) %>%
      group_by(key) %>%
      summarise(n = n(), s = sum(y), s2 = sum(y^2), sp = sum(p), mx = max(y),
                .groups = "drop")
    tibble(key = keys_apply) %>%
      left_join(stats, by = "key", na_matches = "never") %>%
      mutate(
        n    = coalesce(n, 0L),
        s    = coalesce(s, 0), s2 = coalesce(s2, 0), sp = coalesce(sp, 0),
        mean = (s + k * mu) / (n + k),
        raw  = (sp + k * mu_raw) / (n + k),
        # within-group sum of squares, shrunk with the overall variance
        ss   = if_else(n > 0, pmax(s2 - s^2 / pmax(n, 1L), 0), 0),
        sd   = sqrt((ss + k * var_g) / (n + k)),
        max  = if_else(n > 0, mx, mu)
      ) %>%
      dplyr::select(mean, raw, sd, max)
  }
  
  for (col in cols) {
    oof <- matrix(NA_real_, nrow(train), 4, dimnames = list(NULL, c("mean", "raw", "sd", "max")))
    # fold f is encoded from the other four, the test set from all of them
    for (f in seq_len(n_folds)) {
      fit <- fold_id != f
      oof[!fit, ] <- as.matrix(encode(train[[col]][fit], y[fit], p[fit], train[[col]][!fit]))
    }
    tst <- encode(train[[col]], y, p, test[[col]])
    
    train[[paste0("te_", col)]] <- oof[, "mean"]
    test[[paste0("te_", col)]]  <- tst$mean
    if (col %in% extended_cols) {
      for (k in c("raw", "sd", "max")) {
        train[[paste0("te_", col, "_", k)]] <- oof[, k]
        test[[paste0("te_", col, "_", k)]]  <- tst[[k]]
      }
    }
  }
  
  list(train = train, test = test, fold_id = fold_id)
}


### Choosing the model columns -----------------------------------------
# Throws out the text columns and the raw counts we already have a log
# version of. What is left is all numeric, which is what glmnet, ranger
# and xgboost need.
select_features <- function(df) {
  drop_cols <- c(
    # text and list columns
    "name", "release_date", "release_date_formated", "estimated_owners",
    "estimated_owners_f", "supported_languages", "full_audio_languages",
    "developers", "publishers", "categories", "genres", "tags",
    # raw values we replaced with a log version or a dummy
    "peak_ccu", "required_age", "dlc_count", "positive", "negative",
    "sum_reviews", "achievements", "recommendations",
    "average_playtime_forever", "median_playtime_forever",
    "average_playtime_two_weeks", "median_playtime_two_weeks",
    "owners_mid", "age_days", "publisher_n_games", "developer_n_games",
    "windows", "mac", "linux",
    # almost always 0 (99.97%), so useless
    "user_score"
  )
  df %>%
    dplyr::select(-any_of(drop_cols)) %>%
    mutate(across(where(is.logical), as.integer))
}


### Run train and test through the same code ---------------------------
# pool for counting games per publisher / developer: train + test
all_games <- bind_rows(
  dplyr::select(training_data_raw, publishers, developers),
  dplyr::select(test_data_raw,     publishers, developers)
)

training_data_clean <- clean_data(training_data_raw, ref = training_data_raw, count_pool = all_games)
test_data_clean     <- clean_data(test_data_raw,     ref = training_data_raw, count_pool = all_games)

te <- add_target_encoding(training_data_clean, test_data_clean)
fold_id <- te$fold_id   # we reuse these folds for the CV in Section 2

train_model <- select_features(te$train) %>% mutate(log_price = log(price))
test_model  <- select_features(te$test)


## 1.3  Resulting feature set: checks ----------------------------------
# the test set may only be missing price and log_price
setdiff(names(train_model), names(test_model))
setdiff(names(test_model),  names(train_model))

# missing values, both should be empty
na_train <- colSums(is.na(train_model))
na_test  <- colSums(is.na(test_model))
na_train[na_train > 0]
na_test[na_test > 0]

# everything except ID has to be numeric
all(sapply(dplyr::select(train_model, -ID), is.numeric))

dim(train_model)
dim(test_model)

# Note for Section 2: ID is not a feature (update_role(ID, "id") in
# tidymodels), price or log_price is what we predict.


## Exploration: the figures and numbers of Section 1 -------------------
#
# Same order as 1.2, each block first the raw column and then what we
# made of it. Uses the helpers from 1.2, so the figures read the data
# the same way the cleaning does. Goes into output/:
#   fig_1_price.pdf                  Figure 1
#   fig_2_age_owners.pdf             Figure 2
#   fig_3_publisher_consistency.pdf  Figure 3
#   fig_4_feature_correlations.pdf   only a check, not in the report
#   feature_counts.csv               Table 1
#   key_numbers.csv                  every number we quote in the text

stopifnot(exists("training_data_raw"), exists("test_data_raw"),
          exists("train_model"), exists("split_items"))
dir.create("output", showWarnings = FALSE)

train   <- training_data_raw
n_train <- nrow(train)

# the same thresholds as in clean_data(), otherwise the figures and the
# text would not match
min_games_genre <- 100
min_games_cat   <- 1000
min_games_lang  <- 2000
n_tags_keep     <- 150
cat_drop        <- c("Family Sharing", "Single-player", "Steam Achievements")
all_lang_cutoff <- 50

### Plot settings and helpers ------------------------------------------
main_colour   <- "#0072B2"
accent_colour <- "#D55E00"

theme_set(theme_minimal(base_size = 9) +
            theme(panel.grid.minor = element_blank(),
                  legend.position = "top"))

usd          <- function(x) paste0("$", formatC(x, format = "fg", big.mark = ","))
price_breaks <- c(0.5, 1, 2, 5, 10, 20, 50, 100)

save_fig <- function(plot, name, height = 7) {
  print(plot)
  ggsave(file.path("output", paste0(name, ".pdf")), plot,
         width = 16, height = height, units = "cm")
}

# geometric mean price, and the ratio between games with and without
# some property. Every "x times as expensive" in the text comes from
# price_ratio().
gmean       <- function(x) exp(mean(log(x)))
price_ratio <- function(mask) gmean(train$price[mask]) / gmean(train$price[!mask])
has_label   <- function(column, label) str_detect(coalesce(column, ""), stringr::fixed(label))

# every number we use in the text goes through kn() and is written out
# at the end, so we can check the text against the data
key_numbers <- list()
kn <- function(name, value, digits = 2) {
  if (is.numeric(value)) value <- round(value, digits)
  key_numbers[[name]] <<- value
  cat(sprintf("  %-38s %s\n", name, format(value)))
}


### Scope and missing values (report 1.1) ------------------------------
cat("\n-- scope --\n")
kn("n_train", n_train, 0)
kn("n_test", nrow(test_data_raw), 0)

# only the label columns and the two ID columns have gaps at all
na_pct <- sapply(train, function(x) 100 * mean(is.na(x)))
print(round(na_pct[na_pct > 0], 2))
kn("na_categories_pct", na_pct[["categories"]], 1)
kn("na_genres_pct", na_pct[["genres"]], 1)
kn("na_developers_pct", na_pct[["developers"]], 1)
kn("na_publishers_pct", na_pct[["publishers"]], 1)


### Price: the target (Figure 1) ---------------------------------------
cat("\n-- target --\n")
kn("price_mean", mean(train$price))
kn("price_median", median(train$price))

# prices are not continuous, almost everything sits on the usual store
# price points. That is where the spikes in Figure 1a come from.
cents <- round(train$price * 100) %% 100
kn("share_ending_ninetynine_or_fortynine_pct", 100 * mean(cents %in% c(99, 49)), 0)

# mean and median as lines in both panels
price_stats <- tibble(stat  = c("Median", "Mean"),
                      value = c(median(train$price), mean(train$price)))
stat_lines <- list(
  geom_vline(data = price_stats, aes(xintercept = value, linetype = stat),
             colour = accent_colour, linewidth = 0.5),
  scale_linetype_manual(values = c(Median = "solid", Mean = "dashed"), name = NULL)
)

fig_1a <- ggplot(train, aes(price)) +
  geom_histogram(binwidth = 1, boundary = 0, fill = main_colour,
                 colour = "white", linewidth = 0.1) +
  stat_lines +
  scale_x_continuous(labels = usd, limits = c(0, 60), breaks = seq(0, 60, 10)) +
  scale_y_continuous(labels = scales::comma, expand = expansion(mult = c(0, 0.05))) +
  labs(x = "Price (USD)", y = "Number of games", tag = "(a)")

# the same on a log axis, where it looks roughly symmetric
fig_1b <- ggplot(train, aes(price)) +
  geom_histogram(bins = 45, fill = main_colour, colour = "white", linewidth = 0.1) +
  stat_lines +
  scale_x_log10(labels = usd, breaks = price_breaks) +
  scale_y_continuous(labels = scales::comma, expand = expansion(mult = c(0, 0.05))) +
  labs(x = "Price (USD, log axis)", y = NULL, tag = "(b)")

save_fig((fig_1a | fig_1b) + plot_layout(guides = "collect") &
           theme(plot.tag = element_text(size = rel(1), face = "bold")),
         "fig_1_price", height = 5.5)


### Release date: age of a game (Figure 2a) ----------------------------
# the models use the age and not the year, so we plot the age too
cat("\n-- age --\n")
train <- train %>%
  mutate(release   = mdy(release_date, locale = "C"),
         age_years = as.numeric(max(release) - release) / 365.25,
         age_bin   = floor(age_years))
kn("newest_release", format(max(train$release), "%d %B %Y"))

# bins with few games are noisy, so only those with 100 or more
by_age <- train %>%
  group_by(age_bin) %>%
  summarise(n = n(), median = median(price), mean = mean(price),
            q25 = quantile(price, 0.25), q75 = quantile(price, 0.75), .groups = "drop") %>%
  filter(n >= 100)
print(by_age, n = Inf)

kn("median_price_newest", by_age$median[by_age$age_bin == 0])
kn("median_price_four_years", by_age$median[by_age$age_bin == 4])

fig_2a <- ggplot(by_age, aes(age_bin)) +
  geom_ribbon(aes(ymin = q25, ymax = q75), fill = main_colour, alpha = 0.15) +
  geom_line(aes(y = median, linetype = "Median"), colour = main_colour, linewidth = 0.6) +
  geom_line(aes(y = mean, linetype = "Mean"), colour = accent_colour, linewidth = 0.6) +
  scale_y_continuous(labels = usd, limits = c(0, NA)) +
  scale_linetype_manual(values = c(Median = "solid", Mean = "dashed"), name = NULL) +
  labs(x = "Age in years (0 = newest release in the data)", y = "Price (USD)", tag = "(a)") +
  guides(linetype = guide_legend(override.aes = list(colour = c(accent_colour, main_colour))))


### Reach: owners, peak users, recommendations (Figure 2b) -------------
cat("\n-- reach --\n")
owners_top  <- c("2000000 - 5000000", "5000000 - 10000000", "10000000 - 20000000",
                 "20000000 - 50000000", "50000000 - 100000000")
owner_order <- c("0 - 0", "0 - 20000", "20000 - 50000", "50000 - 100000",
                 "100000 - 200000", "200000 - 500000", "500000 - 1000000",
                 "1000000 - 2000000", owners_top)
# short labels for the axis; top five classes pooled as in 1.2
owner_short <- c("0", "0-20k", "20-50k", "50-100k", "100-200k", "200-500k",
                 "0.5-1m", "1-2m", rep("2m+", 5))

train <- train %>%
  mutate(owner_class = factor(owner_short[match(estimated_owners, owner_order)],
                              levels = unique(owner_short)),
         owners_zero = estimated_owners == "0 - 0")

kn("share_owners_zero_recent_pct", 100 * mean(year(train$release[train$owners_zero]) >= 2025), 0)
kn("median_price_owners_zero", median(train$price[train$owners_zero]))
kn("median_price_owners_min", median(train$price[train$estimated_owners == "20000 - 50000"]))
kn("median_price_owners_top",
   median(train$price[train$estimated_owners %in% c("1000000 - 2000000", owners_top)]))
kn("n_games_pooled_top_class", sum(train$estimated_owners %in% owners_top), 0)
kn("n_games_smallest_owner_class", min(table(factor(train$estimated_owners, levels = owners_top))), 0)
# the correlation is near zero because the relation is U-shaped. One
# linear term cannot capture that, and the zero class sits at 0 in the
# log midpoint instead of at the bottom of the scale.
kn("corr_owners_log_price", cor(train_model$owners_log, train_model$log_price), 2)
kn("share_peak_ccu_zero_pct", 100 * mean(train$peak_ccu == 0), 0)
kn("share_recommendations_zero_pct", 100 * mean(train$recommendations == 0), 0)

# the zero class gets its own colour: it is a group of its own, not
# simply the bottom of the owner scale
fig_2b <- ggplot(train, aes(owner_class, price, colour = owners_zero, fill = owners_zero)) +
  geom_boxplot(alpha = 0.25, outlier.size = 0.2, outlier.alpha = 0.15, linewidth = 0.3) +
  scale_y_log10(labels = usd, breaks = price_breaks) +
  scale_colour_manual(values = c(`TRUE` = accent_colour, `FALSE` = main_colour), guide = "none") +
  scale_fill_manual(values = c(`TRUE` = accent_colour, `FALSE` = main_colour), guide = "none") +
  labs(x = "Estimated owners", y = "Price (USD, log axis)", tag = "(b)") +
  theme(axis.text.x = element_text(angle = 35, hjust = 1))

save_fig((fig_2a | fig_2b) + plot_layout(widths = c(1, 1.1)) &
           theme(plot.tag = element_text(size = rel(1), face = "bold")),
         "fig_2_age_owners", height = 6.5)


### Reviews, playtime, scores, age rating, platforms -------------------
cat("\n-- reviews, playtime, scores, platforms --\n")
reviews <- train$positive + train$negative
few     <- reviews >= 1 & reviews <= 9
kn("share_few_reviews_pct", 100 * mean(few), 1)
# this is why we smooth the positive share: with only a few reviews a
# clean 100 per cent is normal, not a sign of a good game
kn("share_perfect_among_few_pct", 100 * mean(train$positive[few] == reviews[few]), 0)
kn("share_playtime_zero_pct", 100 * mean(train$average_playtime_forever == 0), 0)
kn("share_no_dlc_pct", 100 * mean(train$dlc_count == 0), 0)

has_score <- train$metacritic_score > 0
kn("share_no_metacritic_pct", 100 * mean(!has_score), 1)
kn("ratio_price_with_metacritic", price_ratio(has_score))
# whether there is a score and how high it is are two different things,
# so we keep the dummy next to the score
kn("corr_metacritic_within", cor(train$metacritic_score[has_score], log(train$price[has_score])), 2)
kn("share_user_score_zero_pct", 100 * mean(train$user_score == 0), 2)
kn("n_age_restricted", sum(train$required_age > 0), 0)
kn("ratio_price_age_restricted", price_ratio(train$required_age > 0))
kn("share_mac_pct", 100 * mean(as.logical(train$mac)), 0)
kn("share_linux_pct", 100 * mean(as.logical(train$linux)), 0)


### Languages ----------------------------------------------------------
cat("\n-- languages --\n")
lang     <- clean_lang_list(train$supported_languages)
lang_tab <- item_counts(lang)
n_lang   <- lengths(split_items(lang))
kn("n_lang_dummies", sum(as.integer(lang_tab) >= min_games_lang), 0)
kn("max_languages", max(n_lang), 0)
kn("n_all_language_games", sum(n_lang >= all_lang_cutoff), 0)
kn("share_without_english_pct",
   100 * mean(!vapply(split_items(lang), function(v) "English" %in% v, logical(1))), 0)

# price by number of languages, in buckets. It does not just go up or
# down, and the whole negative correlation comes from the last bucket.
buckets <- tibble(n_lang, price = train$price) %>%
  mutate(bucket = cut(n_lang, c(-1, 0, 1, 5, 15, all_lang_cutoff - 1, Inf),
                      labels = c("0", "1", "2-5", "6-15", "16-49", "50+"))) %>%
  group_by(bucket) %>%
  summarise(n = n(), typical_price = round(gmean(price), 2), .groups = "drop")
print(buckets)
kn("gmean_price_one_language", buckets$typical_price[buckets$bucket == "1"])
kn("gmean_price_six_to_fifteen", buckets$typical_price[buckets$bucket == "6-15"])
kn("gmean_price_all_languages", buckets$typical_price[buckets$bucket == "50+"])
kn("corr_n_languages", cor(n_lang, log(train$price)), 2)
kn("corr_n_languages_without_block",
   cor(n_lang[n_lang < all_lang_cutoff], log(train$price[n_lang < all_lang_cutoff])), 2)


### Content labels: categories, genres, tags ---------------------------
cat("\n-- content labels --\n")
genre_tab <- item_counts(train$genres)
cat_tab   <- item_counts(train$categories)
tag_tab   <- item_counts(train$tags)
kn("n_distinct_labels", length(genre_tab) + length(cat_tab) + length(tag_tab), 0)
kn("share_tags_missing_pct", 100 * mean(is.na(train$tags)), 1)

# the same tag selection as in clean_data(), repeated here for the
# numbers in the text: drop the duplicates first, then take the top 150
norm      <- function(x) tolower(gsub("[^A-Za-z0-9]", "", x))
tag_cand  <- names(tag_tab)[!(norm(names(tag_tab)) %in% norm(c(names(genre_tab), names(cat_tab))))]
tag_keep  <- head(tag_cand, n_tags_keep)
kn("n_genres_kept", sum(as.integer(genre_tab) >= min_games_genre), 0)
kn("n_genres_total", length(genre_tab), 0)
kn("n_categories_kept",
   length(setdiff(names(cat_tab)[as.integer(cat_tab) >= min_games_cat], cat_drop)), 0)
kn("n_categories_total", length(cat_tab), 0)
kn("n_tag_candidates", length(tag_cand), 0)
# how rare the 150th tag is, i.e. where we cut
kn("share_last_kept_tag_pct", 100 * as.integer(tag_tab[tail(tag_keep, 1)]) / n_train, 1)
cat("  tags removed as duplicates:", paste(head(setdiff(names(tag_tab), tag_cand), 6), collapse = ", "), "\n")

# the examples we use in the text: three labels for expensive games,
# three for cheap ones
for (lab in c("VR Supported", "Adjustable Text Size", "Early Access",
              "Casual", "Minimalist", "Logic")) {
  column <- if (lab %in% names(cat_tab)) train$categories else
    if (lab %in% names(genre_tab)) train$genres else train$tags
  kn(paste0("ratio_", gsub(" ", "_", tolower(lab))), price_ratio(has_label(column, lab)))
}

# why we drop three categories by hand: almost every game has the
# first two
kn("share_family_sharing_pct", 100 * mean(has_label(train$categories, "Family Sharing")), 1)
kn("share_single_player_pct", 100 * mean(has_label(train$categories, "Single-player")), 1)
# Steam Achievements is not constant, but it says the same as
# achievements > 0
kn("agreement_achievements_pct",
   100 * mean(has_label(train$categories, "Steam Achievements") == (train$achievements > 0)), 1)


### The game's name ----------------------------------------------------
cat("\n-- name --\n")
nm    <- coalesce(train$name, "")
adult <- str_detect(tolower(nm), "hentai|sex|nsfw|waifu|girls")
kn("n_name_adult", sum(adult), 0)
kn("median_price_name_adult", median(train$price[adult]))
kn("ratio_name_simulator", price_ratio(str_detect(tolower(nm), "simulator")))


### Developers and publishers (Figure 3) -------------------------------
cat("\n-- developers and publishers --\n")
pool <- bind_rows(select(training_data_raw, developers, publishers),
                  select(test_data_raw, developers, publishers))
kn("n_distinct_developers", n_distinct(pool$developers, na.rm = TRUE), 0)
kn("n_distinct_publishers", n_distinct(pool$publishers, na.rm = TRUE), 0)
kn("share_developers_once_pct", 100 * mean(table(pool$developers) == 1), 0)
kn("median_price_developer_missing", median(train$price[is.na(train$developers)]))

# Our argument for the target encoding: for every name with at least
# six games we split them randomly in two halves and plot the typical
# price of one half against the other. If they agree, the name really
# does carry a price level.
set.seed(2026)
split_half <- function(column) {
  train %>%
    filter(!is.na(.data[[column]])) %>%
    group_by(group = .data[[column]]) %>%
    filter(n() >= 6) %>%
    mutate(half = sample(rep(c("A", "B"), length.out = n()))) %>%
    group_by(group, half) %>%
    summarise(typical = gmean(price), .groups = "drop") %>%
    pivot_wider(names_from = half, values_from = typical) %>%
    mutate(type = column)
}
halves <- bind_rows(split_half("developers"), split_half("publishers")) %>%
  mutate(type = recode(type, developers = "Developers", publishers = "Publishers"))
half_cor <- halves %>%
  group_by(type) %>%
  summarise(groups = n(), r = cor(log(A), log(B)), .groups = "drop")
print(half_cor)

kn("split_half_r_developers", half_cor$r[half_cor$type == "Developers"])
kn("split_half_r_publishers", half_cor$r[half_cor$type == "Publishers"])
kn("n_groups_developers", half_cor$groups[half_cor$type == "Developers"], 0)
kn("n_groups_publishers", half_cor$groups[half_cor$type == "Publishers"], 0)
# the check only uses the big groups, so here is how much of the data
# it actually covers
for (col in c("developers", "publishers")) {
  cnt <- table(train[[col]])
  kn(paste0("share_games_in_large_groups_", col, "_pct"),
     100 * mean(coalesce(as.integer(cnt[train[[col]]]), 0L) >= 6), 0)
}
# and how often the encoding can work at all on the test games
kn("share_test_developer_known_pct", 100 * mean(test_data_raw$developers %in% train$developers), 0)
kn("share_test_publisher_known_pct", 100 * mean(test_data_raw$publishers %in% train$publishers), 0)

save_fig(
  ggplot(halves, aes(A, B)) +
    geom_abline(slope = 1, intercept = 0, colour = "grey55", linetype = "dashed", linewidth = 0.3) +
    geom_point(colour = main_colour, alpha = 0.3, size = 0.7) +
    geom_text(data = half_cor, aes(x = 0.6, y = 60,
                                   label = paste0("r = ", round(r, 2), " (", groups, " groups)")),
              hjust = 0, size = 2.8, inherit.aes = FALSE) +
    scale_x_log10(labels = usd, breaks = c(1, 2, 5, 10, 20, 50)) +
    scale_y_log10(labels = usd, breaks = c(1, 2, 5, 10, 20, 50)) +
    facet_wrap(~ type) +
    labs(x = "Typical price of half A of the games (geometric mean)",
         y = "Typical price of half B"),
  "fig_3_publisher_consistency", height = 6)


### Resulting feature set (Table 1) ------------------------------------
cat("\n-- feature set --\n")
features <- setdiff(names(train_model), c("ID", "price", "log_price"))
kn("n_features", length(features), 0)
# 16 name features, 5 of them structural (length, words, colon,
# non-Latin, sequel), so the text talks about 11 keywords
kn("n_name_features", sum(grepl("^name_", features)), 0)

# We count Table 1 off the finished data instead of typing it in, so
# it can never get out of date. Only the numbers come from here, the
# text of the table is in the LaTeX file.
patterns <- c(
  "Reviews"          = "^(sum_reviews_log|positive_log|negative_log|ratio_positive_smooth|has_reviews)$",
  "Counts (log)"     = "^(achievements_log|recommendations_log|average_playtime|median_playtime|playtime_two_weeks_dummy|peak_ccu_log|peak_ccu_zero|dlc_count_log|has_dlc)",
  "Developer/publisher" = "^(publisher_n_games_log|developer_n_games_log|publisher_missing|developer_missing|developer_over10|self_published)$",
  "Genres"           = "^(genre_|n_genres$)",
  "Categories"       = "^(cat_|n_categories$)",
  "Tags"             = "^(tag_|n_tags$|tags_missing$)",
  "Release date"     = "^(age_days_log|release_year|release_month)$",
  "Estimated owners" = "^(owners_zero|owners_log|reviews_per_owner_log|recs_per_owner_log)$",
  "Required age"     = "^age_restricted$",
  "Languages"        = "^(lang_|audio_|n_languages$|n_audio_languages$|std_pack_share$)",
  "Platforms"        = "^(windows_dummy|mac_dummy|linux_dummy|mac_linux_dummy|n_platforms)$",
  "Metacritic"       = "^(metacritic_score|metacritic_dummy)$",
  "Name"             = "^name_",
  "Target encoding"  = "^te_"
)
feature_counts <- tibble(step = names(patterns),
                         features = sapply(patterns, function(p) sum(grepl(p, features))))
print(feature_counts)
# the stopifnot catches a feature that no pattern matches
stopifnot(sum(feature_counts$features) == length(features))
write_csv(feature_counts, "output/feature_counts.csv")

# correlation with the target, one or two features per group
cors <- tibble(feature = features,
               r = as.numeric(cor(as.matrix(train_model[features]), train_model$log_price)))
kn("corr_te_publishers", cors$r[cors$feature == "te_publishers"])
kn("corr_te_developers", cors$r[cors$feature == "te_developers"])
# no other feature comes close to the two encodings
kn("max_abs_corr_other", max(abs(cors$r[!str_starts(cors$feature, "te_")])))

shown <- c("te_publishers", "te_developers", "peak_ccu_log", "recommendations_log",
           "owners_log", "sum_reviews_log", "ratio_positive_smooth",
           "average_playtime_forever_log", "dlc_count_log", "metacritic_score",
           "age_days_log", "n_languages", "lang_all", "developer_n_games_log",
           "self_published", "n_categories", "n_tags", "name_adult", "name_simulator")
stopifnot(all(shown %in% features))

save_fig(
  cors %>%
    filter(feature %in% shown) %>%
    mutate(label = str_replace_all(feature, "_", " ")) %>%
    ggplot(aes(r, reorder(label, r))) +
    geom_col(width = 0.7, fill = main_colour) +
    geom_vline(xintercept = 0, colour = "grey40", linewidth = 0.3) +
    scale_x_continuous(limits = c(-0.3, 0.6)) +
    labs(x = "Pearson correlation with log price", y = NULL),
  "fig_4_feature_correlations", height = 8)


### Write out the key numbers ------------------------------------------
write_csv(tibble(key = names(key_numbers),
                 value = map_chr(key_numbers, ~ format(.x, trim = TRUE))),
          "output/key_numbers.csv")
cat("\nDone:", length(key_numbers), "key numbers, 4 figures written to output/\n")

# theme_set() above applies to all plots, also the ones in Section 2,
# so we set it back here
theme_set(theme_grey())


# 2  Methods ------------------------------------------------------------
#
# 2.1 sets up the validation, 2.2 runs the models in the order of the
# report: baseline, splines, ridge, lasso, regression tree, bagging,
# random forest, XGBoost, ensemble. Every model goes through the same
# steps (recipe, model spec, workflow, tuning, final fit on all the
# training data) and writes a CSV with ID and price for the test set.
# Packages: tidymodels, glmnet, ranger, xgboost, rpart.plot, and
# finetune + lme4 for racing.
#
# Tuning results go into model_cache/, so only the first run is slow.
# New data or new settings give a new cache folder. Careful: changing
# only the code of one model does not, so delete its .rds by hand.
#
# Tried and did not help: more tags, target encoding on tags / genres /
# categories, the name as bag-of-words, name-stem encoding, NNLS
# stacking, more RF trees, recalibration, extra weight on the expensive
# games, sqrt and log as target, feature selection, price classes.

library(tidymodels)
library(rpart.plot)

tidymodels_prefer()
set.seed(42)

# Racing (finetune and lme4): after 3 of the 5 folds it throws out the
# settings that are clearly worse. That saves a lot of time, so we can
# try more XGBoost settings in the same runtime. Without the two
# packages it just uses tune_grid.
use_racing <- requireNamespace("finetune", quietly = TRUE) &&
  requireNamespace("lme4", quietly = TRUE)
cat("Racing:", if (use_racing) "an" else "aus (finetune/lme4 nicht installiert)", "\n")

# ranger and xgboost already run on several cores themselves.
# doParallel from the slides does not work with tune >= 2.0 any more.
n_threads <- max(1L, parallel::detectCores() - 1L, na.rm = TRUE)

if (quick_run) {
  idx         <- sample(nrow(train_model), 8000)
  train_model <- train_model[idx, ]
  fold_id     <- fold_id[idx]
}

# Grid sizes and tree numbers all in one place. ranger is slow with so
# many predictors, so 100 trees instead of the 500 from the slides.
settings <- list(
  trees_bag   = if (quick_run) 20  else 50,     # bagging
  trees_rf    = if (quick_run) 30  else 100,    # random forest
  # the number of trees has to fit the learning rate. We measured it:
  # 2,000 trees with learn_rate ~0.02 beat 1,000 (4.675 vs 4.696).
  trees_xgb   = if (quick_run) 100 else 2000,   # XGBoost
  levels_tree = if (quick_run) 3   else 10,     # grid regression tree
  levels_rf   = if (quick_run) c(2, 2) else c(3, 2),  # grid RF: mtry, min_n
  size_xgb    = if (quick_run) 4 else if (use_racing) 30 else 15,  # XGBoost round 1
  size_xgb2   = if (quick_run) 3 else if (use_racing) 12 else 10,  # XGBoost round 2
  log_target  = use_log_target
)

file_suffix <- if (use_log_target) "_log" else ""


## Data for the models -------------------------------------------------
# target is what the models learn; price and log_price have to go, or
# the answer would sit in the features. price_usd keeps the real price
# for the RMSE, min_price and max_price cap the predictions later.
price_usd <- train_model$price
min_price <- min(price_usd)   # 0.49: no training game is cheaper
max_price <- max(price_usd)   # 99.99: and none is more expensive

steam_train <- train_model %>%
  mutate(target = if (use_log_target) log_price else price) %>%
  dplyr::select(-price, -log_price)
steam_test <- test_model

n_pred <- ncol(steam_train) - 2L   # number of predictors, without target and ID


## 2.1  Validation design ----------------------------------------------
# Not vfold_cv() but the same five folds the target encoding used in
# Section 1 (fold_id), so a validation game is scored with an encoding
# that does not hold its own price, just like a test game.
steam_folds <- manual_rset(
  splits = lapply(sort(unique(fold_id)), function(k) {
    make_splits(
      list(analysis = which(fold_id != k), assessment = which(fold_id == k)),
      data = steam_train
    )
  }),
  ids = paste0("Fold", sort(unique(fold_id)))
)

# we keep the out-of-fold predictions: the RMSE in USD and the
# true-vs-predicted plots are built from them
ctrl_grid     <- control_grid(save_pred = TRUE)
ctrl_resample <- control_resamples(save_pred = TRUE)


## Cache ---------------------------------------------------------------
# The folder name holds a hash of data, folds and settings, so if one
# of them changes we get a new folder instead of a stale result.
cache_dir <- file.path(
  "model_cache",
  paste0(if (quick_run) "quick" else "full", "_",
         substr(rlang::hash(list(steam_train, fold_id, settings)), 1, 10))
)
if (use_cache) dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)

# a tuning result contains a copy of the training data in every fold.
# We throw that out before saving and add it back when loading.
strip_splits <- function(res) {
  if (inherits(res, "tune_results")) {
    res$splits <- lapply(res$splits, function(s) { s$data <- s$data[0, ]; s })
  }
  res
}
restore_splits <- function(res) {
  if (inherits(res, "tune_results")) {
    res$splits <- steam_folds$splits[match(res$id, steam_folds$id)]
  }
  res
}

# runs expr once and saves it, after that it is only loaded
cached <- function(name, expr) {
  path <- file.path(cache_dir, paste0(name, ".rds"))
  if (use_cache && file.exists(path)) {
    cat("aus Cache geladen:", name, "\n")
    return(restore_splits(readRDS(path)))
  }
  t0  <- Sys.time()
  res <- expr
  cat(name, "fertig nach", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min\n")
  if (use_cache) saveRDS(strip_splits(res), path)
  res
}


## Recipes -------------------------------------------------------------
# For the tree models. All features are numeric already, but we leave
# step_novel and step_dummy in, as in the slides.
steam_recipe <-
  recipe(formula = target ~ ., data = steam_train) %>%
  update_role(ID, new_role = "id") %>%
  step_novel(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors())

# For the linear models: splines on the seven continuous features from
# report 2.2, so the regression can bend and not only draw a straight
# line. step_lincomb drops exact dependencies (n_platforms = windows +
# mac + linux), step_normalize puts everything on the same scale, which
# ridge and lasso need.
spline_recipe <- steam_recipe %>%
  step_ns(age_days_log, owners_log, ratio_positive_smooth, sum_reviews_log,
          peak_ccu_log, te_developers, te_publishers, deg_free = tune()) %>%
  step_lincomb(all_numeric_predictors()) %>%
  step_normalize(all_numeric_predictors())


## Helper functions ----------------------------------------------------

# turns a prediction into USD (with a log target: exp() times the
# smearing factor) and caps it at the price range of the training data
to_usd <- function(pred, smear = 1) {
  usd <- if (use_log_target) exp(pred) * smear else pred
  pmin(pmax(usd, min_price), max_price)
}

# out-of-fold predictions in USD, for every setting. The smearing
# factor comes from the out-of-fold residuals, not from the training.
oof_usd <- function(res) {
  collect_predictions(res) %>%
    group_by(.config) %>%
    mutate(
      smear    = if (use_log_target) mean(exp(target - .pred)) else 1,
      pred_usd = to_usd(.pred, smear),
      price    = price_usd[.row]
    ) %>%
    ungroup()
}

# RMSE in USD per setting, averaged over the folds, best first. We use
# this instead of show_best(), which with a log target would report the
# RMSE on the log scale. With racing only settings that ran through all
# five folds count, otherwise the comparison is unfair.
rmse_usd <- function(res) {
  params <- collect_metrics(res) %>%
    dplyr::select(-any_of(c(".metric", ".estimator", "mean", "n", "std_err"))) %>%
    distinct()
  oof_usd(res) %>%
    group_by(.config, id) %>%
    summarise(rmse = sqrt(mean((pred_usd - price)^2)),
              smear = dplyr::first(smear), .groups = "drop") %>%
    group_by(.config) %>%
    summarise(rmse_usd = mean(rmse), std_err = sd(rmse) / sqrt(n()),
              n_folds = n(), smear = dplyr::first(smear), .groups = "drop") %>%
    dplyr::filter(n_folds == max(n_folds)) %>%
    left_join(params, by = ".config") %>%
    arrange(rmse_usd)
}

# the best hyperparameters by RMSE in USD, instead of select_best()
select_best_usd <- function(eval) {
  eval %>%
    dplyr::slice(1) %>%
    dplyr::select(-rmse_usd, -std_err, -n_folds, -smear)
}

# racing if finetune is installed, otherwise normal tune_grid
tune_model <- function(wf, grid) {
  if (use_racing) {
    finetune::tune_race_anova(
      wf, resamples = steam_folds, grid = grid,
      control = finetune::control_race(save_pred = TRUE, verbose_elim = TRUE)
    )
  } else {
    tune_grid(wf, resamples = steam_folds, grid = grid, control = ctrl_grid)
  }
}

# real price against out-of-fold prediction of the best setting
# (report 3.4, Figure 6 for XGBoost)
plot_true_vs_pred <- function(res, eval, title) {
  oof_usd(res) %>%
    dplyr::filter(.config == eval$.config[1]) %>%
    ggplot(aes(x = price, y = pred_usd)) +
    geom_point(alpha = 0.15) +
    geom_abline(color = "red") +
    coord_obs_pred() +
    labs(title = title, x = "price (USD)", y = "Vorhersage in USD (out-of-fold)")
}

# variable importance (report 3.3, Figure 5 for XGBoost). ranger and
# xgboost give it to us directly, so we do not need vip::vip.
importance_table <- function(final_fit, n = 20) {
  eng <- extract_fit_engine(final_fit)
  imp <- if (inherits(eng, "ranger")) {
    tibble(Variable = names(eng$variable.importance),
           Importance = unname(eng$variable.importance))
  } else {
    xgboost::xgb.importance(model = eng) %>%
      as_tibble() %>%
      transmute(Variable = Feature, Importance = Gain)
  }
  dplyr::slice_max(imp, Importance, n = n)
}
plot_importance <- function(imp, title) {
  ggplot(imp, aes(x = Importance, y = reorder(Variable, Importance))) +
    geom_col() +
    labs(title = title, y = NULL)
}

# Fits the final model on all training data and predicts the test set.
# We only keep the predictions, the model itself would be far too big.
# n_seeds > 1 averages several fits: XGBoost picks random rows and
# columns per tree, so the result depends on the seed, and averaging
# takes that out. Measured: 4.675 -> 4.660 (t = 5.40).
final_predictions <- function(final_wf, importance = FALSE, n_seeds = 1) {
  fits <- map(seq_len(n_seeds), function(i) {
    set.seed(1000 + i)                      # covers ranger
    wf   <- final_wf
    spec <- extract_spec_parsnip(wf)
    if (n_seeds > 1 && spec$engine == "xgboost") {
      # xgboost uses its own RNG -> seed as an engine argument
      wf <- update_model(wf, set_engine(spec, "xgboost",
                                        nthread = n_threads, seed = 1000 + i))
    }
    fit(wf, data = steam_train)
  })
  preds <- map(fits, ~ predict(.x, new_data = steam_test)$.pred)
  list(pred       = reduce(preds, `+`) / length(preds),
       importance = if (importance) importance_table(fits[[1]]) else NULL)
}

# The same seed averaging inside the CV, otherwise Table 3 would show a
# one-seed value next to a submission that used five.
cv_seed_averaged <- function(wf, n_seeds = 5) {
  map_dbl(seq_along(steam_folds$splits), function(i) {
    sp   <- steam_folds$splits[[i]]
    tr_i <- as.integer(sp, data = "analysis")
    te_i <- as.integer(sp, data = "assessment")
    preds <- map(seq_len(n_seeds), function(s) {
      set.seed(1000 + s)
      spec <- extract_spec_parsnip(wf)
      w    <- if (spec$engine == "xgboost") {
        update_model(wf, set_engine(spec, "xgboost",
                                    nthread = n_threads, seed = 1000 + s))
      } else wf
      predict(fit(w, data = steam_train[tr_i, ]),
              new_data = steam_train[te_i, ])$.pred
    })
    pred_raw <- reduce(preds, `+`) / n_seeds
    # smearing factor as in oof_usd(), so the number is in USD even
    # with use_log_target = TRUE
    smear <- if (use_log_target) {
      mean(exp(steam_train$target[te_i] - pred_raw))
    } else 1
    pred <- to_usd(pred_raw, smear)
    sqrt(mean((pred - price_usd[te_i])^2))
  })
}

# test prediction in USD -> the CSV with ID and price for the submission
write_predictions <- function(pred, file, smear = 1) {
  out <- tibble(ID = steam_test$ID, price = to_usd(pred, smear))
  stopifnot(nrow(out) == nrow(steam_test),
            identical(out$ID, test_model$ID),
            !anyNA(out$price))
  file <- sub("\\.csv$", paste0(file_suffix, ".csv"), file)
  write_csv(out, file)
  cat("geschrieben:", file, "(", nrow(out), "Zeilen )\n")
  invisible(out)
}


## 2.2  Models ---------------------------------------------------------

### Null model (baseline) ----------------------------------------------
# always predicts the mean price of the training folds. Everything else
# is measured against this.
baseline_rmse <- map_dbl(steam_folds$splits, function(s) {
  mu <- mean(price_usd[as.integer(s, data = "analysis")])
  y  <- price_usd[as.integer(s, data = "assessment")]
  sqrt(mean((y - mu)^2))
})


### Spline model: linear regression with natural splines ---------------
# The warning "prediction from rank-deficient fit" is harmless: some
# columns are almost dependent in some folds and lm drops them.
lm_wf <- workflow() %>%
  add_model(linear_reg() %>% set_engine("lm")) %>%
  add_recipe(spline_recipe)

# the only thing we tune are the degrees of freedom, the same value for
# all seven spline terms
lm_res <- cached("lm_splines", tune_grid(
  lm_wf, resamples = steam_folds,
  grid = tibble(deg_free = c(2, 3, 4, 6)), control = ctrl_grid
))
lm_eval <- rmse_usd(lm_res)
print(lm_eval)

best_df <- select_best_usd(lm_eval)$deg_free
lm_final <- cached("lm_splines_final",
                   final_predictions(finalize_workflow(lm_wf, select_best_usd(lm_eval))))
write_predictions(lm_final$pred, "predictions_linear_regression.csv", smear = lm_eval$smear[1])


### Ridge and lasso ----------------------------------------------------
# both use the spline features with the degrees of freedom from above,
# so the three linear models only differ in the penalty
spline_recipe_best <- finalize_recipe(spline_recipe, tibble(deg_free = best_df))
penalty_grid <- grid_regular(penalty(range = c(-4, 0)), levels = 20)

ridge_wf <- workflow() %>%
  add_model(linear_reg(penalty = tune(), mixture = 0) %>% set_engine("glmnet")) %>%
  add_recipe(spline_recipe_best)
lasso_wf <- workflow() %>%
  add_model(linear_reg(penalty = tune(), mixture = 1) %>% set_engine("glmnet")) %>%
  add_recipe(spline_recipe_best)

ridge_res <- cached("ridge", tune_grid(ridge_wf, resamples = steam_folds,
                                       grid = penalty_grid, control = ctrl_grid))
lasso_res <- cached("lasso", tune_grid(lasso_wf, resamples = steam_folds,
                                       grid = penalty_grid, control = ctrl_grid))
# the autoplots show whether the best lambda is inside our grid
print(autoplot(ridge_res))
print(autoplot(lasso_res))
ridge_eval <- rmse_usd(ridge_res)
lasso_eval <- rmse_usd(lasso_res)

ridge_final <- cached("ridge_final",
                      final_predictions(finalize_workflow(ridge_wf, select_best_usd(ridge_eval))))
lasso_final <- cached("lasso_final",
                      final_predictions(finalize_workflow(lasso_wf, select_best_usd(lasso_eval))))
write_predictions(ridge_final$pred, "predictions_ridge.csv", smear = ridge_eval$smear[1])
write_predictions(lasso_final$pred, "predictions_lasso.csv", smear = lasso_eval$smear[1])


### Regression tree ----------------------------------------------------
# xval = 0: otherwise rpart runs its own 10-fold CV on top of ours
# maxcompete / maxsurrogate = 0: no backup splits, we have no NAs
tree_spec <- decision_tree(cost_complexity = tune()) %>%
  set_engine("rpart", xval = 0, maxcompete = 0, maxsurrogate = 0) %>%
  set_mode("regression")

tree_wf <- workflow() %>%
  add_model(tree_spec) %>%
  add_recipe(steam_recipe)

# the cost complexity decides how big the tree gets
tree_grid <- grid_regular(cost_complexity(range = c(-6, -2)),
                          levels = settings$levels_tree)

tree_res <- cached("tree", tune_grid(
  tree_wf, resamples = steam_folds, grid = tree_grid, control = ctrl_grid
))
# careful: autoplot shows the RMSE on the scale of the target, so on
# the log scale if use_log_target is TRUE. rmse_usd() is comparable.
print(autoplot(tree_res))
tree_eval <- rmse_usd(tree_res)
print(tree_eval)

tree_best <- select_best_usd(tree_eval)
print(plot_true_vs_pred(tree_res, tree_eval, "Regression Tree"))

# the tuned tree is way too big to read, so we only plot the top splits
# and only save the cut-down version
tree_final <- cached("tree_final", {
  fit_obj <- fit(finalize_workflow(tree_wf, tree_best), data = steam_train)
  list(pred   = predict(fit_obj, new_data = steam_test)$.pred,
       pruned = rpart::prune(extract_fit_engine(fit_obj), cp = 0.01))
})
rpart.plot(tree_final$pruned, roundint = FALSE)

write_predictions(tree_final$pred, "predictions_regression_tree.csv",
                  smear = tree_eval$smear[1])


### Bagging ------------------------------------------------------------
# bagging is a random forest that uses all predictors at every split.
# ranger instead of randomForest: same thing, but much faster here.
bag_spec <- rand_forest(mtry = .cols(), trees = settings$trees_bag) %>%
  set_engine("ranger", num.threads = n_threads, importance = "impurity") %>%
  set_mode("regression")

bag_wf <- workflow() %>%
  add_model(bag_spec) %>%
  add_recipe(steam_recipe)

# nothing to tune here (as in the slides), the CV is only there for the
# comparison in Section 3.1
bag_res <- cached("bagging", fit_resamples(
  bag_wf, resamples = steam_folds, control = ctrl_resample
))
bag_eval <- rmse_usd(bag_res)
print(bag_eval)

bag_final <- cached("bagging_final", final_predictions(bag_wf, importance = TRUE))

print(plot_true_vs_pred(bag_res, bag_eval, "Bagging"))
print(plot_importance(bag_final$importance, "Bagging"))

write_predictions(bag_final$pred, "predictions_bagging.csv", smear = bag_eval$smear[1])


### Random forest ------------------------------------------------------
rf_spec <- rand_forest(mtry = tune(), trees = settings$trees_rf, min_n = tune()) %>%
  set_engine("ranger", num.threads = n_threads, importance = "impurity") %>%
  set_mode("regression")

rf_wf <- workflow() %>%
  add_model(rf_spec) %>%
  add_recipe(steam_recipe)

# mtry: ranger uses sqrt(p) by default, randomForest p/3. The runtime
# grows with mtry, so we stop the grid at 100.
rf_grid <- grid_regular(
  mtry(range = c(20L, min(100L, n_pred))),
  min_n(range = c(2L, 10L)),
  levels = settings$levels_rf
)

rf_res <- cached("random_forest", tune_model(rf_wf, rf_grid))
print(autoplot(rf_res))
rf_eval <- rmse_usd(rf_res)
print(rf_eval)

rf_best  <- select_best_usd(rf_eval)
rf_final <- cached("random_forest_final",
                   final_predictions(finalize_workflow(rf_wf, rf_best), importance = TRUE))

print(plot_true_vs_pred(rf_res, rf_eval, "Random Forest"))
print(plot_importance(rf_final$importance, "Random Forest"))

rf_test_pred <- write_predictions(rf_final$pred, "predictions_random_forest.csv",
                                  smear = rf_eval$smear[1])


### XGBoost ------------------------------------------------------------
# stop_iter is in because the trees are fixed at 2,000. Real early
# stopping with a smaller learning rate was not better: it costs 10% of
# the training data for the validation set.
xgb_spec <- boost_tree(
  trees          = settings$trees_xgb,
  stop_iter      = 50,
  tree_depth     = tune(),
  min_n          = tune(),
  loss_reduction = tune(),
  sample_size    = tune(),
  mtry           = tune(),
  learn_rate     = tune()
) %>%
  set_engine("xgboost", nthread = n_threads) %>%
  set_mode("regression")

xgb_wf <- workflow() %>%
  add_recipe(steam_recipe) %>%
  add_model(xgb_spec)

# Round 1, a rough space-filling design (grid_latin_hypercube() from
# the slides is grid_space_filling() in newer dials versions). We
# narrowed the ranges: 30 points over six dimensions is not a lot, so
# ranges that always lost would only waste points. First attempts gave:
#   tree_depth  6 -> 4.714 | 8 -> 4.693 | 10 -> 4.708, flatter worse
#   learn_rate  0.05 was worse than 0.02-0.03 at every tree number
set.seed(42)
xgb_grid1 <- grid_space_filling(
  tree_depth(range = c(6L, 10L)),            # was c(3L, 10L)
  min_n(range = c(2L, 25L)),                 # was c(2L, 40L)
  loss_reduction(range = c(-4, 0)),          # was c(-4, 1)
  sample_size = sample_prop(range = c(0.6, 1)),   # was c(0.5, 1)
  mtry(range = c(80L, min(250L, n_pred))),   # was c(30L, n_pred)
  learn_rate(range = c(-1.9, -1.5)),         # 0.013 to 0.032, was 0.01 to 0.1
  size = settings$size_xgb
)

xgb_res1 <- cached("xgboost_runde1", tune_model(xgb_wf, xgb_grid1))
print(autoplot(xgb_res1))
xgb_eval1 <- rmse_usd(xgb_res1)
print(xgb_eval1)

# round 2 searches more closely around the winner of round 1: first
# rough, then targeted, like the slides do it for the random forest
b <- select_best_usd(xgb_eval1)
set.seed(43)
xgb_grid2 <- grid_space_filling(
  tree_depth(range = c(max(3L, b$tree_depth - 2L), b$tree_depth + 2L)),
  min_n(range = c(max(2L, b$min_n - 10L), b$min_n + 10L)),
  loss_reduction(range = log10(b$loss_reduction) + c(-1, 1)),
  sample_size = sample_prop(range = c(max(0.4, b$sample_size - 0.15),
                                      min(1, b$sample_size + 0.15))),
  mtry(range = c(max(20L, b$mtry - 60L), min(n_pred, b$mtry + 60L))),
  learn_rate(range = log10(b$learn_rate) + c(-0.2, 0.2)),
  size = settings$size_xgb2
)
xgb_res2  <- cached("xgboost_runde2", tune_model(xgb_wf, xgb_grid2))
xgb_eval2 <- rmse_usd(xgb_res2)
print(xgb_eval2)

# round 2 does not have to be better, so we take whichever round won
best_round <- if (xgb_eval2$rmse_usd[1] < xgb_eval1$rmse_usd[1]) 2 else 1
xgb_res    <- if (best_round == 2) xgb_res2  else xgb_res1
xgb_eval   <- if (best_round == 2) xgb_eval2 else xgb_eval1
cat("XGBoost: beste Konfiguration aus Runde", best_round,
    "mit RMSE", round(xgb_eval$rmse_usd[1], 3), "USD\n")

xgb_best  <- select_best_usd(xgb_eval)
# the "_s5" in the cache name is important, otherwise it would load the
# old one-seed result
xgb_final <- cached(paste0("xgboost_final_runde", best_round, "_s5"),
                    final_predictions(finalize_workflow(xgb_wf, xgb_best),
                                      importance = TRUE, n_seeds = 5))

# Figure 6 (report 3.4) and Figure 5 (report 3.3)
print(plot_true_vs_pred(xgb_res, xgb_eval, "XGBoost"))
print(plot_importance(xgb_final$importance, "XGBoost"))

xgb_test_pred <- write_predictions(xgb_final$pred, "predictions_xgboost.csv",
                                   smear = xgb_eval$smear[1])

# CV value for the seed averaging, so that Table 3 judges the same
# prediction we actually hand in. FALSE skips it and saves the time.
eval_seed_cv  <- TRUE
xgb_seed_rmse <- if (eval_seed_cv) {
  cached("xgboost_cv_seed5",
         cv_seed_averaged(finalize_workflow(xgb_wf, xgb_best), n_seeds = 5))
} else NULL
if (!is.null(xgb_seed_rmse)) {
  cat("XGBoost, über 5 Seeds gemittelt, CV-RMSE:",
      round(mean(xgb_seed_rmse), 4), "USD\n")
}


### Ensemble of random forest and XGBoost ------------------------------
# prediction = w * random forest + (1 - w) * XGBoost, both already in
# USD. We pick the weight on the out-of-fold predictions, so the test
# data is not involved.
oof <- inner_join(
  oof_usd(rf_res) %>%
    dplyr::filter(.config == rf_eval$.config[1]) %>%
    dplyr::select(id, .row, price, pred_rf = pred_usd),
  oof_usd(xgb_res) %>%
    dplyr::filter(.config == xgb_eval$.config[1]) %>%
    dplyr::select(.row, pred_xgb = pred_usd),
  by = ".row"
)

ens_weights <- seq(0, 1, by = 0.05)
ens_rmse <- map_dbl(ens_weights, function(w) {
  sqrt(mean((w * oof$pred_rf + (1 - w) * oof$pred_xgb - oof$price)^2))
})
w_rf <- ens_weights[which.min(ens_rmse)]
cat("Bestes Gewicht: Random Forest", w_rf, "/ XGBoost", 1 - w_rf, "\n")

# Figure 4 (report 3.2): RMSE for each weight
print(
  ggplot(tibble(w = ens_weights, rmse = ens_rmse), aes(x = w, y = rmse)) +
    geom_line() +
    geom_point() +
    geom_vline(xintercept = w_rf, color = "red", linetype = "dashed") +
    labs(title = "Ensemble: RMSE je Gewicht",
         x = "Gewicht Random Forest (Rest: XGBoost)", y = "RMSE in USD (out-of-fold)")
)

# RMSE per fold for Table 3. The weight for fold k comes only from the
# other four folds: picking w on the same predictions we then judge it
# on makes the number look too good and would not be comparable with
# the other models. No better RMSE, just an honest one. (NNLS stacking
# instead of the grid search did not help either: 4.683.)
ens_folds <- sort(unique(oof$id))
ens_fold_rmse <- tibble(
  id   = ens_folds,
  rmse = map_dbl(ens_folds, function(k) {
    tr_i <- oof$id != k                   # the other four folds
    w_k  <- ens_weights[which.min(map_dbl(ens_weights, function(w) {
      mean((w * oof$pred_rf[tr_i] + (1 - w) * oof$pred_xgb[tr_i] -
              oof$price[tr_i])^2)
    }))]
    te_i <- !tr_i
    pred <- w_k * oof$pred_rf[te_i] + (1 - w_k) * oof$pred_xgb[te_i]
    sqrt(mean((pred - oof$price[te_i])^2))
  })
)

# for the submission we use the weight from all out-of-fold predictions
ens_test_pred <- tibble(
  ID    = rf_test_pred$ID,
  price = w_rf * rf_test_pred$price + (1 - w_rf) * xgb_test_pred$price
)
ens_file <- paste0("predictions_ensemble", file_suffix, ".csv")
write_csv(ens_test_pred, ens_file)
cat("geschrieben:", ens_file, "(", nrow(ens_test_pred), "Zeilen )\n")


# 3  Results -----------------------------------------------------------

## 3.1  Model comparison (Table 3) -------------------------------------
# CV-RMSE in USD of the best setting per model, plus how much better
# it is than the baseline
rmse_comparison <- bind_rows(
  "Lineare Regression + Splines" = dplyr::slice(lm_eval, 1),
  "Ridge"                        = dplyr::slice(ridge_eval, 1),
  "Lasso"                        = dplyr::slice(lasso_eval, 1),
  "Regression Tree"              = dplyr::slice(tree_eval, 1),
  "Bagging"                      = dplyr::slice(bag_eval, 1),
  "Random Forest"                = dplyr::slice(rf_eval, 1),
  "XGBoost"                      = dplyr::slice(xgb_eval, 1),
  .id = "model"
) %>%
  dplyr::select(model, rmse_cv = rmse_usd, std_err) %>%
  add_row(model   = "Ensemble (RF + XGBoost)",
          rmse_cv = mean(ens_fold_rmse$rmse),
          std_err = sd(ens_fold_rmse$rmse) / sqrt(nrow(ens_fold_rmse))) %>%
  add_row(model   = "Baseline (Mittelwert)",
          rmse_cv = mean(baseline_rmse),
          std_err = sd(baseline_rmse) / sqrt(length(baseline_rmse))) %>%
  arrange(rmse_cv) %>%
  mutate(besser_als_baseline = paste0(round(100 * (1 - rmse_cv / mean(baseline_rmse)), 1), " %"))

# the seed-averaged version is the one we handed in, so it gets its own
# row and the table is sorted again
if (!is.null(xgb_seed_rmse)) {
  rmse_comparison <- rmse_comparison %>%
    add_row(model   = "XGBoost (5 Seeds gemittelt)",
            rmse_cv = mean(xgb_seed_rmse),
            std_err = sd(xgb_seed_rmse) / sqrt(length(xgb_seed_rmse))) %>%
    arrange(rmse_cv) %>%
    mutate(besser_als_baseline =
             paste0(round(100 * (1 - rmse_cv / mean(baseline_rmse)), 1), " %"))
}

cat("\nZielvariable:", if (use_log_target) "log(price)" else "price",
    "– RMSE jeweils in USD\n")
print(rmse_comparison)
write_csv(rmse_comparison, paste0("rmse_comparison", file_suffix, ".csv"))


## 3.2  Tuned hyperparameters (Table 2) --------------------------------
# one row per model, saved as tuning_summary.csv

param_labels <- c(
  deg_free        = "degrees of freedom",
  penalty         = "penalty (lambda)",
  cost_complexity = "cost complexity (c_p)",
  mtry            = "m_try",
  min_n           = "minimal node size",
  tree_depth      = "tree depth",
  loss_reduction  = "loss reduction",
  sample_size     = "sample share",
  learn_rate      = "learning rate"
)

fmt_value <- function(v) format(signif(v, 3), scientific = FALSE, drop0trailing = TRUE)

# whatever a model tuned goes into its row, so the table cannot get out
# of sync with the code above
summary_row <- function(eval, model) {
  best   <- select_best_usd(eval) %>% dplyr::select(-.config)
  params <- names(best)
  labels <- coalesce(unname(param_labels[params]), params)
  values <- vapply(params, function(p) fmt_value(as.numeric(best[[p]])), character(1))
  tibble(
    Model                   = model,
    `Tuned hyperparameters` = paste(labels, collapse = ", "),
    `Selected values`       = paste(paste0(labels, " = ", values), collapse = ", ")
  )
}

# bagging and the ensemble have no tuning result, so we write those two
# rows by hand
tuning_summary <- bind_rows(
  summary_row(lm_eval,    "Linear regression + splines"),
  summary_row(ridge_eval, "Ridge"),
  summary_row(lasso_eval, "Lasso"),
  summary_row(tree_eval,  "Regression tree"),
  tibble(Model = "Bagging",
         `Tuned hyperparameters` = "none (not tuned)",
         `Selected values` = "-"),
  summary_row(rf_eval,    "Random forest"),
  summary_row(xgb_eval,   "XGBoost"),
  tibble(Model = "Ensemble (RF + XGBoost)",
         `Tuned hyperparameters` = "weight of random forest (w)",
         `Selected values` = paste0("w = ", w_rf))
)

print(tuning_summary, n = Inf, width = Inf)
write_csv(tuning_summary, paste0("tuning_summary", file_suffix, ".csv"))

# for a nicer table in the report (e.g. R Markdown):
# knitr::kable(tuning_summary)

cat("\nDurchlauf komplett: Abschnitte 3 bis 6 sind durchgelaufen.\n")


# 4  Figures for the model section -------------------------------------
#
# Three figures from Section 2 are only drawn on screen and never
# saved. We draw them again here in the format of Section 1 (same
# theme, same colours, 16 cm wide PDF in output/) and with English
# labels:
#   fig_5_xgboost_fit.pdf         real price against prediction
#   fig_6_xgboost_importance.pdf  the twenty most important features
#   fig_7_ensemble_weight.pdf     CV-RMSE for each ensemble weight
#
# Uses save_fig(), main_colour, accent_colour and usd() from Section 1,
# so that has to have run.

stopifnot(exists("save_fig"), exists("xgb_res"), exists("xgb_eval"),
          exists("xgb_final"), exists("ens_rmse"))
dir.create("output", showWarnings = FALSE)

# Section 1 set the theme back to the ggplot default at the end, so we
# take the theme of the exploration again
theme_set(theme_minimal(base_size = 9) +
            theme(panel.grid.minor = element_blank(),
                  legend.position = "top"))


### Figure 5: real price against out-of-fold prediction (XGBoost) ------
# one point per game, from the best setting. A point on the diagonal is
# an exact prediction. The bands come from the usual store price points,
# which most games sit on.
xgb_oof <- oof_usd(xgb_res) %>%
  dplyr::filter(.config == xgb_eval$.config[1])

save_fig(
  ggplot(xgb_oof, aes(price, pred_usd)) +
    geom_point(colour = main_colour, alpha = 0.07, size = 0.3) +
    geom_abline(colour = accent_colour, linewidth = 0.4) +
    coord_obs_pred() +
    scale_x_continuous(labels = usd) +
    scale_y_continuous(labels = usd) +
    labs(x = "Price (USD)", y = "Out-of-fold prediction (USD)"),
  "fig_5_xgboost_fit", height = 8)


### Figure 6: variable importance (XGBoost) ----------------------------
# gain: how much a feature improved the loss function, summed over all
# splits it was used in and scaled to one. Only the twenty largest.
save_fig(
  xgb_final$importance %>%
    mutate(label = str_replace_all(Variable, "_", " ")) %>%
    ggplot(aes(Importance, reorder(label, Importance))) +
    geom_col(width = 0.7, fill = main_colour) +
    scale_x_continuous(expand = expansion(mult = c(0, 0.05))) +
    labs(x = "Importance (gain)", y = NULL),
  "fig_6_xgboost_importance", height = 8)


### Figure 7: RMSE of the ensemble per weight --------------------------
# prediction = w * random forest + (1 - w) * XGBoost, both in USD.
# w = 0 is XGBoost alone, w = 1 the random forest alone. The dashed
# line is the weight we picked on the out-of-fold predictions.
ens_curve <- tibble(w = ens_weights, rmse = ens_rmse)

save_fig(
  ggplot(ens_curve, aes(w, rmse)) +
    geom_line(colour = main_colour, linewidth = 0.6) +
    geom_point(colour = main_colour, size = 0.9) +
    geom_vline(xintercept = w_rf, colour = accent_colour,
               linetype = "dashed", linewidth = 0.4) +
    annotate("text",
             x = w_rf + if (w_rf > 0.5) -0.03 else 0.03,
             y = max(ens_curve$rmse),
             hjust = if (w_rf > 0.5) 1 else 0,
             size = 2.8, colour = accent_colour,
             label = paste0("selected weight w = ", w_rf)) +
    scale_y_continuous(labels = usd) +
    labs(x = "Weight of the random forest (remainder: XGBoost)",
         y = "RMSE (USD, out-of-fold)"),
  "fig_7_ensemble_weight", height = 6)