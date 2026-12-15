## Dataset
### Graph
The user IDs, labels, and a matrix filled with all ones that represents the initial features of user nodes are saved in the `node.csv` file.
Each row in the `edge.csv` file represents an edge in the graph. The columns `src` and `dst` represent the node IDs of the two endpoints of this edge, and `r1`...`r8` represent the weights of the eight types of relationships of this edge.
This graph is obtained by filtering the original orders of the test set, and the original orders are stored in the folder named `Transactions`.
### orders
The `Transactions` folder stores the original orders used for training and testing. The `order_time` column represents the time of the transaction, while `id` and `sku_id` represent the user who made the transaction and the product number ordered by the user. The columns `r1`...`r8` represent the values of the eight anonymized relationships, and if they are empty, it means that the order does not involve this type of relationship.