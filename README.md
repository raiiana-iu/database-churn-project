- build and start containers
docker compose up -d --build
- application logs 
docker compose logs app
- show docker container in  terminal
docker compose ps
- docker volume 
docker volume ls
- inspect volume
docker volume inspect ...
- Total customers
SELECT COUNT(*) FROM customers;

- First 10 customer records
SELECT * FROM customers LIMIT 10;

- Predictoin in database
SELECT * FROM predictions
ORDER BY prediction_id DESC
LIMIT 5;

- Connect 2 tables
SELECT *
FROM customers
JOIN predictions
On customers.customer_id = predictions.customer_id;



In database.py, I use SQLAlchemy to connect my Python project to PostgreSQL. The connection URL is retrieved from an environment variable.

First, I retrieve and preprocess customer data. Then I split the dataset into training and testing sets. Random Forest creates multiple decision trees that learn different patterns. It combines their predictions to produce the final result. Finally, I evaluate the model and save the results in PostgreSQL.