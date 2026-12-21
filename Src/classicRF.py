import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier as rf
import pickle
from imblearn.over_sampling import SMOTENC
from os.path import exists
from sklearn.preprocessing import StandardScaler
import category_encoders as ce
from sklearn.feature_selection import chi2
from scipy.stats import spearmanr
import json
from sklearn.metrics import f1_score, average_precision_score
from sklearn.pipeline import Pipeline
from google.colab import drive

drive.mount('/content/drive')

import sys
sys.path.append('/content/drive/My Drive/Colab Notebooks/SalesReinforcer/Src/')
import dataPrep

def splitBetweenTrainAndDev(df):
  train,dev = train_test_split(df,test_size=0.2,random_state=51)
  return train,dev

def trainAndTestModel(model, train, dev):
  model.fit(train.drop(columns=['isSubscribed']), train['isSubscribed'])
  train_predictions = model.predict(train.drop(columns=['isSubscribed']))
  dev_predictions = model.predict(dev.drop(columns=['isSubscribed']))
  trainScore = f1_score(train['isSubscribed'], train_predictions)
  testScore = f1_score(dev['isSubscribed'], dev_predictions)
  return trainScore, testScore

def createModel(criterion, nEstimators, maxDepth, maxFeatures):
  return rf(criterion=criterion, n_estimators=nEstimators, max_depth=maxDepth, max_features=maxFeatures)

def createSortedScoreVsHyperparameterDF(scoreVsHyperparameterDictionary):
  return pd.DataFrame(scoreVsHyperparameterDictionary).sort_values(by=['devScore','trainScore'],ascending=False)

def appendToHyperparameterDictionary(scoreVsHyperparameterDictionary, criterion, nEstimators, maxDepth, maxFeatures, trainScore, devScore):
  scoreVsHyperparameterDictionary['criterion'].append(criterion)
  scoreVsHyperparameterDictionary['nEstimators'].append(nEstimators)
  scoreVsHyperparameterDictionary['maxDepth'].append(maxDepth)
  scoreVsHyperparameterDictionary['maxFeatures'].append(maxFeatures)
  scoreVsHyperparameterDictionary['trainScore'].append(trainScore)
  scoreVsHyperparameterDictionary['devScore'].append(devScore)
  return scoreVsHyperparameterDictionary

def modelExistsInDrive(filename):
  # Drive mounts to /content/drive/My Drive/
  fullName = f"/content/drive/My Drive/Colab Notebooks/SalesReinforcer/Models/{filename}"
  return exists(fullName)

def saveModelToDrive(data,filename):
  # Drive mounts to /content/drive/My Drive/
  fullName = f"/content/drive/My Drive/Colab Notebooks/SalesReinforcer/Models/{filename}"
  pickle.dump(data, open(fullName, 'wb'))

def retrieveModelFromDrive(filename):
  # Drive mounts to /content/drive/My Drive/
  fullName = f"/content/drive/My Drive/Colab Notebooks/SalesReinforcer/Models/{filename}"
  return pickle.load(open(fullName, 'rb'))

def adjustRange(dfColumn):
  # Ensure min and max are called as methods on a pandas Series
  col_min = dfColumn.min()
  col_max = dfColumn.max()

  if col_min != col_max:
    return np.arange(col_min, col_max + 1, 1) # Include col_max in the range

  # Handle the case where all values are the same
  return np.arange(2, 2 * col_max, 1)




def main():
  print("Loading training and development data...", flush=True)
  train = dataPrep.retrieveCSVFromDrive("SalesReinforcerTrain.csv")
  dev = dataPrep.retrieveCSVFromDrive("SalesReinforcerDev.csv")

  X_subtrain = train.drop(columns=['isSubscribed'])
  y_subtrain = train['isSubscribed']
  X_dev = dev.drop(columns=['isSubscribed'])
  y_dev = dev['isSubscribed']

  pipeline = Pipeline([
      ("rf", rf(random_state=51))
  ])

  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=51)

  search = RandomizedSearchCV(
      pipeline,
      param_distributions={
          "rf__n_estimators": [100, 300, 500],
          "rf__max_depth": [5, 10, 20, None],
          "rf__min_samples_leaf": [1, 2, 5, 10],
          "rf__max_features": ["sqrt", 0.5, 0.75],
          "rf__class_weight": [None, "balanced", "balanced_subsample"],
      },
      scoring="average_precision",
      cv=cv,
      n_iter=40,
      n_jobs=-1,
      random_state=51,
      verbose=3,
  )
  print("Starting 40 candidates across 5 folds (200 fits), followed by refitting the best model...", flush=True)
  search.fit(X_subtrain, y_subtrain)

  print("Search and refit complete. Tuning the development-set threshold...", flush=True)
  model = search.best_estimator_.named_steps["rf"]

  probabilities = search.best_estimator_.predict_proba(X_dev)[:, 1]
  thresholds = np.linspace(0.01, 0.99, 99)
  threshold_scores = [
      f1_score(y_dev, probabilities >= threshold)
      for threshold in thresholds
  ]
  best_threshold = thresholds[np.argmax(threshold_scores)]

  print("Threshold selected. Saving the model and results...", flush=True)
  model.best_threshold_ = float(best_threshold)
  saveModelToDrive(model, "baseRandomForest.pkl")

  dev_predictions = probabilities >= best_threshold
  train_predictions = model.predict(X_subtrain)
  train_f1 = f1_score(y_subtrain, train_predictions)
  dev_f1 = f1_score(y_dev, dev_predictions)
  dev_average_precision = average_precision_score(y_dev, probabilities)

  cv_results = pd.DataFrame(search.cv_results_).sort_values(
      by="mean_test_score", ascending=False
  )
  display(cv_results[[
      "rank_test_score", "mean_test_score", "std_test_score", "params"
  ]].head(20))
  dataPrep.saveCSVToDrive(
      cv_results[["rank_test_score", "mean_test_score", "std_test_score", "params"]],
      "BestHyperparameters.csv"
  )

  print("Best parameters:", search.best_params_)
  print(f"Best CV average precision: {search.best_score_:.6f}")
  print(f"Tuned classification threshold: {best_threshold:.2f}")
  print(f"Train F1: {train_f1:.6f}")
  print(f"Dev F1: {dev_f1:.6f}")
  print(f"Dev average precision: {dev_average_precision:.6f}")
  print("Training complete.", flush=True)

  return model, search, best_threshold


if __name__ == "__main__":
  main()
