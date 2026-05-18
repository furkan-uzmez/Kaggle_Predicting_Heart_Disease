---
title: "Predicting Heart Disease"
source: "https://www.kaggle.com/competitions/playground-series-s6e2/overview"
author:
published:
created: 2026-05-12
description: "Playground Series - Season 6 Episode 2"
tags:
  - "clippings"
---
Kaggle uses cookies from Google to deliver and enhance the quality of its services and to analyze traffic.

OK, Got it.

## Overview

**Welcome to the 2026 Kaggle Playground Series!** We plan to continue in the spirit of previous playgrounds, providing interesting and approachable datasets for our community to practice their machine learning skills, and anticipate a competition each month.

**Your Goal:** Predict the likelihood of heart disease.

Start

Feb 1, 2026

Close

Mar 1, 2026

### Evaluation

The evaluation section describes how submissions will be scored and how participants should format their submissions. You don't need a sub-title at the top; the page title appears above. Below is an example of a typical evaluation page.

---

Submissions are evaluated on [area under the ROC curve](http://en.wikipedia.org/wiki/Receiver_operating_characteristic) between the predicted probability and the observed target.

## Submission File

For each `id` in the test set, you must predict a probability for the `Heart Disease` target. The file should contain a header and have the following format:

```
id,Heart Disease
630000,0.2
630001,0.3
630002,0.1
etc.
```

### Timeline

- **Start Date** - February 1, 2026
- **Entry Deadline** - Same as the Final Submission Deadline
- **Team Merger Deadline** - Same as the Final Submission Deadline
- **Final Submission Deadline** - February 28, 2026

All deadlines are at 11:59 PM UTC on the corresponding day unless otherwise noted. The competition organizers reserve the right to update the contest timeline if they deem it necessary.

### About the Tabular Playground Series

The goal of the Tabular Playground Series is to provide the Kaggle community with a variety of fairly light-weight challenges that can be used to learn and sharpen skills in different aspects of machine learning and data science. The duration of each competition will generally only last a few weeks, and may have longer or shorter durations depending on the challenge.

### Synthetically-Generated Datasets

The dataset for this Playground competition was generated synthetically from a deep learning model. We use synthetic data to create a fun, beginner-friendly "sandbox" where we can provide interesting datasets with named features while keeping the test labels private.

Please Note: While our generation techniques have improved over years, synthetic data is not a perfect replica of the real world. You may encounter "artifacts"—patterns or correlations that do not exist in reality—and slight gaps between the synthetic and original distributions. Our goal is to provide a high-quality learning experience, and we rely on your feedback to help us close the gap between synthetic and real data in future competitions.

### Prizes

**Please note:** In order to encourage more participation from beginners, Kaggle merchandise will only be awarded once per person in this series. If a person has previously won, we'll skip to the next team.

### Citation

Yao Yan, Walter Reade, Elizabeth Park. Predicting Heart Disease. https://kaggle.com/competitions/playground-series-s6e2, 2026. Kaggle.

## Competition Host

Kaggle## Prizes & Awards

Swag

Does not award Points or Medals

## Participation

9,345 Entrants

4,507 Participants

4,370 Teams

44,008 Submissions



## Dataset Description

The dataset for this competition (both train and test) was generated from a deep learning model trained on the Heart disease prediction dataset. Feature distributions are close to, but not exactly the same, as the original. Feel free to use the original dataset as part of this competition, both to explore differences as well as to see whether incorporating the original in training improves model performance.
Files

    train.csv - the training set, where Heart Disease is the targe
    test.csv - the test set
    sample_submission.csv - a sample submission file in the correct format
