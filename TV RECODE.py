import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout, Embedding, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2


from google.colab import drive
drive.mount('/content/drive')


!wget http://files.grouplens.org/datasets/movielens/ml-latest-small.zip
!unzip ml-latest-small.zip


ratings = pd.read_csv('ml-latest-small/ratings.csv')
movies = pd.read_csv('ml-latest-small/movies.csv')


print("Ratings dataset shape:", ratings.shape)
print("Movies dataset shape:", movies.shape)
print("\nRatings head:")
print(ratings.head())
print("\nMovies head:")
print(movies.head())


ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')


ratings = ratings.sort_values(['userId', 'timestamp'])


user_encoder = LabelEncoder()
movie_encoder = LabelEncoder()
ratings['user_encoded'] = user_encoder.fit_transform(ratings['userId'])
ratings['movie_encoded'] = movie_encoder.fit_transform(ratings['movieId'])


scaler = MinMaxScaler()
ratings['rating_normalized'] = scaler.fit_transform(ratings['rating'].values.reshape(-1, 1))


def create_sequences(df, sequence_length=10):
    sequences = []
    targets = []
    user_groups = df.groupby('user_encoded')
    
    for _, group in user_groups:
        user_ratings = group.sort_values('timestamp').values
        for i in range(len(user_ratings) - sequence_length):
            seq = user_ratings[i:i+sequence_length]
            target = user_ratings[i+sequence_length][4]  
            sequences.append(seq[:, [0, 2, 4]])  
            targets.append(target)
    
    return np.array(sequences), np.array(targets)

sequence_length = 10
X, y = create_sequences(ratings, sequence_length)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


num_users = ratings['user_encoded'].nunique()
num_movies = ratings['movie_encoded'].nunique()
embedding_dim = 64
gru_units = 128
learning_rate = 0.001
batch_size = 64
epochs = 30


def build_gru_model():
 
    user_input = tf.keras.Input(shape=(sequence_length,), name='user_input')
    movie_input = tf.keras.Input(shape=(sequence_length,), name='movie_input')
    rating_input = tf.keras.Input(shape=(sequence_length, 1), name='rating_input')
    
  
    user_embedding = Embedding(input_dim=num_users, output_dim=embedding_dim)(user_input)
    movie_embedding = Embedding(input_dim=num_movies, output_dim=embedding_dim)(movie_input)
    
  
    concat = tf.keras.layers.Concatenate(axis=-1)([user_embedding, movie_embedding, rating_input])
    

    gru1 = GRU(gru_units, return_sequences=True, kernel_regularizer=l2(0.01))(concat)
    dropout1 = Dropout(0.2)(gru1)
    gru2 = GRU(gru_units//2, kernel_regularizer=l2(0.01))(dropout1)
    dropout2 = Dropout(0.2)(gru2)
    
   
    output = Dense(1, activation='sigmoid')(dropout2)
    
    model = tf.keras.Model(inputs=[user_input, movie_input, rating_input], outputs=output)
    
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='mean_squared_error',
        metrics=['mae']
    )
    
    return model

model = build_gru_model()
model.summary()


X_train_users = X_train[:, :, 0]
X_train_movies = X_train[:, :, 1]
X_train_ratings = X_train[:, :, 2].reshape(-1, sequence_length, 1)

X_test_users = X_test[:, :, 0]
X_test_movies = X_test[:, :, 1]
X_test_ratings = X_test[:, :, 2].reshape(-1, sequence_length, 1)


early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)


history = model.fit(
    [X_train_users, X_train_movies, X_train_ratings],
    y_train,
    batch_size=batch_size,
    epochs=epochs,
    validation_split=0.1,
    callbacks=[early_stopping],
    verbose=1
)


test_loss, test_mae = model.evaluate(
    [X_test_users, X_test_movies, X_test_ratings],
    y_test,
    verbose=0
)


y_pred = model.predict([X_test_users, X_test_movies, X_test_ratings])


y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
y_pred_original = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()


rmse = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
print(f"\nTest RMSE: {rmse:.4f}")


plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Mean Squared Error')
plt.legend()
plt.grid(True)
plt.show()


plt.figure(figsize=(10, 6))
plt.scatter(y_test_original, y_pred_original, alpha=0.3)
plt.plot([0.5, 5], [0.5, 5], 'r--')
plt.title('Actual vs Predicted Ratings')
plt.xlabel('Actual Ratings')
plt.ylabel('Predicted Ratings')
plt.grid(True)
plt.show()


errors = y_test_original - y_pred_original
plt.figure(figsize=(10, 6))
sns.histplot(errors, bins=30, kde=True)
plt.title('Distribution of Prediction Errors')
plt.xlabel('Prediction Error (Actual - Predicted)')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()


k = 5
kf = KFold(n_splits=k, shuffle=True, random_state=42)
rmse_scores = []

for train_index, val_index in kf.split(X):
    X_train_kf, X_val_kf = X[train_index], X[val_index]
    y_train_kf, y_val_kf = y[train_index], y[val_index]
    
    
    X_train_users_kf = X_train_kf[:, :, 0]
    X_train_movies_kf = X_train_kf[:, :, 1]
    X_train_ratings_kf = X_train_kf[:, :, 2].reshape(-1, sequence_length, 1)
    
    X_val_users_kf = X_val_kf[:, :, 0]
    X_val_movies_kf = X_val_kf[:, :, 1]
    X_val_ratings_kf = X_val_kf[:, :, 2].reshape(-1, sequence_length, 1)
    
 
    model_kf = build_gru_model()
    model_kf.fit(
        [X_train_users_kf, X_train_movies_kf, X_train_ratings_kf],
        y_train_kf,
        batch_size=batch_size,
        epochs=10, 
        verbose=0
    )
    
 
    y_pred_kf = model_kf.predict([X_val_users_kf, X_val_movies_kf, X_val_ratings_kf])
    y_val_original_kf = scaler.inverse_transform(y_val_kf.reshape(-1, 1)).flatten()
    y_pred_original_kf = scaler.inverse_transform(y_pred_kf.reshape(-1, 1)).flatten()
    rmse_kf = np.sqrt(mean_squared_error(y_val_original_kf, y_pred_original_kf))
    rmse_scores.append(rmse_kf)
    print(f"Fold RMSE: {rmse_kf:.4f}")

print(f"\nAverage K-Fold RMSE: {np.mean(rmse_scores):.4f} (±{np.std(rmse_scores):.4f})")


plt.figure(figsize=(10, 6))
plt.bar(range(1, k+1), rmse_scores)
plt.axhline(y=np.mean(rmse_scores), color='r', linestyle='--', label=f'Mean RMSE: {np.mean(rmse_scores):.4f}')
plt.title('RMSE Across K-Fold Validation')
plt.xlabel('Fold Number')
plt.ylabel('RMSE')
plt.legend()
plt.grid(True)
plt.show()


trainable_params = np.sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])

flops = 2 * trainable_params * batch_size * sequence_length
print(f"\nEstimated Training FLOPs per Batch: {flops:.2e}")


models_comparison = {
    'Proposed GRU': rmse,
}


plt.figure(figsize=(12, 6))
plt.bar(models_comparison.keys(), models_comparison.values())
plt.axhline(y=rmse, color='r', linestyle='--', label='Proposed GRU RMSE')
plt.title('RMSE Comparison with Other Models')
plt.xlabel('Models')
plt.ylabel('RMSE')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.show()
