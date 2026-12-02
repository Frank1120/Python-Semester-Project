# Ideas:
# Create a machine learning prediction model that will take all of my Japanese Anki reviews and determine whether or not i will press "again" or "great" (i.e, get the review correct or not)
# Use logistic regression, analyzing multiple prior data points including days since review, previous successful reviews, previous failures, and the previous review interval 

import sqlite3
import pandas as pd
import numpy as np
import sklearn as sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt

def main():
    ml_dataframe, full_dataframe = load_reviews()
    X, y = data_preparation(ml_dataframe)
    model, x_test, y_test = train_model(X, y)
    custom_prediction, accuracy = model_evaluation(model, x_test, y_test)
    confusion_matrix_graph(y_test, custom_prediction, accuracy)
    plt.show()
    print(ml_dataframe)
    additional_calculations(full_dataframe)

def load_reviews():
    # Initial connection to allow sqlite manipulation 
    connection = sqlite3.connect('Semester Project/collection.anki2')

    # Actual machine learning dataframe that pulls particular columns needed to evaluate things like days since review, previous successes/failures, etc. 
    # Removed flds while working with data columns to better visualize without unevenness
    ml_dataframe = pd.read_sql_query('SELECT revlog.id, revlog.cid, ease, lastIvl, revlog.type FROM revlog JOIN cards ON revlog.cid = cards.id ' \
    'JOIN notes ON cards.nid = notes.id ' \
    'WHERE cards.did IN (1691725909438, 1691370644857, 1758915141730, 1758914389578) AND revlog.type < 4', connection
                                )

    full_dataframe = pd.read_sql_query('SELECT revlog.id, revlog.cid, ease, lastIvl, time, revlog.type, flds, due, revlog.ivl, revlog.factor, reps FROM revlog JOIN cards ON revlog.cid = cards.id JOIN notes ON cards.nid = notes.id WHERE cards.did IN (1691725909438, 1691370644857, 1758915141730, 1758914389578)', connection)

    return ml_dataframe, full_dataframe

def data_preparation(ml_dataframe):
    ml_dataframe = ml_dataframe.sort_values(['cid', 'id'])

    # Creating 3 x column's for logistic regression, including adding a third called Successful to determine if the review was successful or not. 
    ml_dataframe['Days Since Review'] = ml_dataframe.groupby('cid')['id'].diff() / 86400000
    ml_dataframe['Successful'] = ml_dataframe['ease'] > 1
    ml_dataframe['Previous Successes'] = ml_dataframe.groupby('cid')['Successful'].cumsum().groupby(ml_dataframe['cid']).shift().astype('Int64')
    inverted = ~ml_dataframe['Successful']

    # The below column was particularly tricky, needing to use groupby twice gave me trouble. Initially I was attempting to cumsum on a NaN value and receiving an error.
    ml_dataframe['Previous Failures'] = inverted.groupby(ml_dataframe['cid']).cumsum().groupby(ml_dataframe['cid']).shift().astype('Int64')

    # Tested lastIvl as a 4th column and the difference was negligible, removing it and continuing to work on accuracy. 

    # Creating a new dataframe with only type = 1, since in Anki, this signifies a regular scheduled review (as opposed to relearning, custom, etc).
    full_training_dataframe = ml_dataframe.query('type == 1').sort_values('id')
    full_training_dataframe['Previous Regular Review Successful'] = full_training_dataframe.groupby('cid')['Successful'].shift()

    # Dropping empty values from Previous Regular Review Successful, necessary because the shift creates null (NaN) values which are unacceptable when fitting a model.
    full_training_dataframe = full_training_dataframe.dropna()

    # Creating x and y axis's with x representing only the data needed to train/make a prediction and y representing whether the respective training/prediction was correct/incorrect.
    X = full_training_dataframe[['Days Since Review', 'Previous Successes', 'Previous Failures', 'Previous Regular Review Successful']]
    y = full_training_dataframe['Successful']
    return X, y

def train_model(X, y):
    # This splits the original x and y lists into two separate lists for each variable, one for training the model and one for testing it. The test size being .20 allocates 20% as leftover data and 80% as training data.
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size = 0.20, shuffle=False)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000))

    # Training and fitting the model
    model.fit(x_train, y_train)
    return model, x_test, y_test
    
def model_evaluation(model, x_test, y_test):
    # Using a custom prediction metric to adjust threshold
    custom_prediction = (model.predict_proba(x_test)[:, 0] <= 0.48).astype(int)
    accuracy = accuracy_score(y_test, custom_prediction)

    return custom_prediction, accuracy

def confusion_matrix_graph(y_test, custom_prediction, accuracy):
    # Confusion Matrix graph that more visually displays the number of predictions correct and incorrect as a 2x2 matrix.
    matrix = ConfusionMatrixDisplay.from_predictions(y_test, custom_prediction, display_labels=["Forgotten", "Remembered"],)
    tn = (matrix.confusion_matrix[0,0] / (matrix.confusion_matrix[0,0] + matrix.confusion_matrix[0, 1]) * 100)
    fn = 100 - tn
    fp = (matrix.confusion_matrix[1,0] / (matrix.confusion_matrix[1,0] + matrix.confusion_matrix[1,1]) * 100)
    tp = 100 - fp
    matrix.text_[0,0].set_text(f"Actually Forgotten\n Reviews: \n{matrix.confusion_matrix[0,0]}\n\nPercent: {tn:.1f}%")
    matrix.text_[0,1].set_text(f"Predicted Forgotten\n Reviews: \n{matrix.confusion_matrix[0,1]}\n\nPercent: {fn:.1f}%")
    matrix.text_[1,0].set_text(f"Predicted Remembered\n Reviews: \n{matrix.confusion_matrix[1,0]}\n\nPercent: {fp:.1f}%")
    matrix.text_[1,1].set_text(f"Actually Remembered\n Reviews: \n{matrix.confusion_matrix[1,1]}\n\nPercent: {tp:.1f}%")

    plt.suptitle("Anki Review Prediction Confusion Matrix")
    plt.title(f"Total accuracy: {accuracy * 100:.2f}%")

def additional_calculations(full_dataframe):
    # Here is where i will include additional ideas such as: take all reviews and find an average amount of time per review, find average ivl, average time the review was at, card with most reviews, etc etc. Especially if my machine learning model is not particularly accurate, also total reviews ever

    # The below section finds the word with the most reviews, the unique id (cid) of that word, splits it using str.split and Anki's unique field splitter (\x1f), and finds the total number of that particular word. 
    cid = full_dataframe['cid'].value_counts().idxmax()
    most_frequent_word = full_dataframe.query('cid == @cid')['flds'].str.split('\x1f', expand=True)
    most_frequent_word_count = len(full_dataframe.query('cid == @cid'))
    print(f"The word I have reviewed the most times is: {most_frequent_word[0].iloc[0]}, with a total number of {most_frequent_word_count}")

    #  Below section calculates average time a review was conducted at, WIP
    average_time = full_dataframe['id'].sum() / len(full_dataframe['id']) / 86400000
    print(average_time)


main()

# Database resource https://github.com/ankidroid/Anki-Android/wiki/Database-Structure
# https://github.com/ankidroid/Anki-Android/wiki/Database%E2%80%90Structure%E2%80%902026#34-revlog--review-log
# Another database resource https://docs.ankiweb.net/manual/stats
