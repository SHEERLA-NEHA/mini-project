import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tkinter import *
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
from sklearn.cluster import KMeans

# Global variables
global filename, df, kms

def upload():
    global filename, df
    filename = filedialog.askopenfilename(initialdir="dataset")
    pathlabel.config(text=filename)
    df = pd.read_csv(filename)
    
    # Replace '?' with NaN
    df.replace('?', np.nan, inplace=True)

    # Fill missing values with mode for each column
    df.fillna(df.mode().iloc[0], inplace=True)
    
    text.delete('1.0', END)
    text.insert(END, 'Dataset loaded\n')
    text.insert(END, "Dataset Size: " + str(len(df)) + "\n")
    text.insert(END, "==================================================================================="+ "\n")
    text.insert(END, "Dataset top 5 rows: " + str((df.head())) + "\n")
    text.insert(END, "==================================================================================="+ "\n")
    text.insert(END, "Dataset shape: " + str((df.shape)) + "\n")

def Gender():
    global df
    if 'Gender' not in df.columns:
        messagebox.showerror("Error", "Gender column not found in the dataset")
        return

    labels = df['Gender'].unique()
    values = df['Gender'].value_counts(ascending=True)
    
    text.delete('1.0', END)
    text.insert(END, "Unique Values In Gender Column: " + str(labels) + "\n")
    text.insert(END, "==================================================================================="+ "\n")
    text.insert(END, "Count Of Unique Values: " + str(values) + "\n")

    fig, (ax0, ax1) = plt.subplots(ncols=2, figsize=(15, 8))
    bar = ax0.bar(x=labels, height=values, width=0.4, align='center', color=['#42a7f5', '#d400ad'])
    ax0.set(title='Count difference in Gender Distribution', xlabel='Gender', ylabel='No. of Customers')
    ax0.set_ylim(0, max(values) + 10)
    ax0.axhline(y=values.iloc[0], color='#d400ad', linestyle='--', label=f'Female ({values.iloc[0]})')
    ax0.axhline(y=values.iloc[1], color='#42a7f5', linestyle='--', label=f'Male ({values.iloc[1]})')
    ax0.legend()

    ax1.pie(values, labels=labels, colors=['#42a7f5', '#d400ad'], autopct='%1.1f%%')
    ax1.set(title='Ratio of Gender Distribution')
    fig.suptitle('Gender Distribution', fontsize=30)
    plt.show()

def age():
    global df
    if 'Age' not in df.columns:
        messagebox.showerror("Error", "Age column not found in the dataset")
        return

    unique_ages = df['Age'].unique()
    max_age_count = df['Age'].value_counts().max()
    mean_age_count = df['Age'].value_counts().mean()
    min_age_count = df['Age'].value_counts().min()

    text.delete('1.0', END)
    text.insert(END, "Unique Values In Age Column: " + str(unique_ages) + "\n")
    text.insert(END, "==================================================================================="+ "\n")

    fig, ax = plt.subplots(figsize=(20, 8))
    sns.set(font_scale=1.5)
    ax = sns.countplot(x=df['Age'], palette='spring')
    ax.axhline(y=max_age_count, linestyle='--', color='#c90404', label=f'Max Age Count ({max_age_count})')
    ax.axhline(y=mean_age_count, linestyle='--', color='#eb50db', label=f'Average Age Count ({mean_age_count:.1f})')
    ax.axhline(y=min_age_count, linestyle='--', color='#046ebf', label=f'Min Age Count ({min_age_count})')
    ax.legend(loc='right')
    ax.set_ylabel('No. of Customers')

    plt.title('Age Distribution', fontsize=20)
    plt.show()

def Age_Gender():
    global df
    if 'Age' not in df.columns or 'Gender' not in df.columns:
        messagebox.showerror("Error", "Age or Gender column not found in the dataset")
        return

    fig, ax = plt.subplots(figsize=(20, 8))
    sns.set(font_scale=1.5)
    ax = sns.countplot(x='Age', hue='Gender', data=df, palette='spring')
    ax.set_ylabel('No. of Customers')
    plt.title('Age and Gender Distribution', fontsize=20)
    plt.show()

def Anual_income():
    global df
    if 'Annual Income (k$)' not in df.columns:
        messagebox.showerror("Error", "Annual Income column not found in the dataset")
        return

    fig, ax = plt.subplots(figsize=(15, 7))
    sns.set(font_scale=1.5)
    ax = sns.histplot(df['Annual Income (k$)'], bins=15, ax=ax, color='orange')
    ax.set_xlabel('Annual Income (in Thousand USD)')
    plt.title('Annual Income Count Distribution of Customers', fontsize=20)
    plt.show()

def AnnualIncome_Gender():
    global df
    if 'Annual Income (k$)' not in df.columns or 'Gender' not in df.columns:
        messagebox.showerror("Error", "Annual Income or Gender column not found in the dataset")
        return

    # Bar plot for Average Annual Income by Gender
    fig, ax = plt.subplots(figsize=(15, 7))
    sns.set(font_scale=1.5, style="whitegrid")
    ax = sns.barplot(x='Gender', y='Annual Income (k$)', data=df, estimator=np.mean, ci=None, palette='coolwarm', edgecolor='black')
    ax.set_ylabel('Average Annual Income (in Thousand USD)')
    ax.set_xlabel('Gender')
    ax.set_title('Average Annual Income by Gender', fontsize=20, fontweight='bold')
    
    # Adding text annotations
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f'{height:.2f}', 
                    (p.get_x() + p.get_width() / 2., height), 
                    ha='center', va='center', 
                    xytext=(0, 10), 
                    textcoords='offset points', 
                    fontweight='bold')
    
    plt.show()

    # Scatter plot for Annual Income per Age by Gender
    fig, ax = plt.subplots(figsize=(15, 7))
    sns.set(font_scale=1.5, style="whitegrid")
    ax = sns.scatterplot(y=df['Annual Income (k$)'], x=df['Age'], hue=df['Gender'], palette='coolwarm', s=100, edgecolor='black', linewidth=0.5)
    ax.set_ylabel('Annual Income (in Thousand USD)')
    ax.set_xlabel('Age')
    ax.set_title('Annual Income per Age by Gender', fontsize=20, fontweight='bold')
    ax.legend(loc='upper right', title='Gender', title_fontsize='13', fontsize='11', frameon=True)
    
    plt.show()


def Spending_Scores():
    global df
    if 'Spending Score (1-100)' not in df.columns:
        messagebox.showerror("Error", "Spending Score column not found in the dataset")
        return

    fig, ax = plt.subplots(figsize=(15,7))
    sns.set(font_scale=1.5)
    ax = sns.boxplot(x='Age', y='Spending Score (1-100)', data=df, palette='pastel')
    ax.set_ylabel('Spending Scores')

    plt.title('Spending Scores Distribution by Age', fontsize=20)
    plt.show()


def cluster():
    global df, kms
    if 'Annual Income (k$)' not in df.columns or 'Spending Score (1-100)' not in df.columns:
        messagebox.showerror("Error", "Age or Spending Score column not found in the dataset")
        return

    clustering_data = df[['Annual Income (k$)', 'Spending Score (1-100)']]

    wcss = []
    for i in range(1, 30):
        km = KMeans(i)
        km.fit(clustering_data)
        wcss.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(15, 7))
    ax = plt.plot(range(1, 30), wcss, linewidth=2, color="red", marker="8")
    plt.axvline(x=5, ls='--')
    plt.ylabel('WCSS')
    plt.xlabel('No. of Clusters (k)')
    plt.title('The Elbow Method', fontsize=20)
    plt.show()

    kms = KMeans(n_clusters=5, init='k-means++')
    kms.fit(clustering_data)

    clusters = clustering_data.copy()
    clusters['Cluster_Prediction'] = kms.fit_predict(clustering_data)
    print(clusters.head())  # You can modify this to display the clusters in the GUI


def Cluster_graph():
    global df, kms
    if 'Annual Income (k$)' not in df.columns or 'Spending Score (1-100)' not in df.columns:
        messagebox.showerror("Error", "Age or Spending Score column not found in the dataset")
        return

    clustering_data = df[['Annual Income (k$)', 'Spending Score (1-100)']]

    wcss = []
    for i in range(1, 30):
        km = KMeans(i)
        km.fit(clustering_data)
        wcss.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(15, 7))
    ax = plt.plot(range(1, 30), wcss, linewidth=2, color="red", marker="8")
    plt.axvline(x=5, ls='--')
    plt.ylabel('WCSS')
    plt.xlabel('No. of Clusters (k)')
    plt.title('The Elbow Method', fontsize=20)
    plt.show()

    kms = KMeans(n_clusters=5, init='k-means++')
    kms.fit(clustering_data)

    clusters = clustering_data.copy()
    clusters['Cluster_Prediction'] = kms.fit_predict(clustering_data)
    print(clusters.head())  # You can modify this to display the clusters in the GUI

    fig, ax = plt.subplots(nrows=3, ncols=2, figsize=(15,20))
    ax[0,0].scatter(x=clusters[clusters['Cluster_Prediction'] == 4]['Annual Income (k$)'],
                    y=clusters[clusters['Cluster_Prediction'] == 4]['Spending Score (1-100)'],
                    s=40, edgecolor='black', linewidth=0.3, c='orange', label='Cluster 1')
    ax[0,0].scatter(x=kms.cluster_centers_[4,0], y=kms.cluster_centers_[4,1],
                    s=120, c='yellow', edgecolor='black', linewidth=0.3)
    ax[0,0].set(xlim=(0,140), ylim=(0,100), xlabel='Annual Income', ylabel='Spending Score', title='Cluster 1')

    ax[0,1].scatter(x=clusters[clusters['Cluster_Prediction'] == 0]['Annual Income (k$)'],
                    y=clusters[clusters['Cluster_Prediction'] == 0]['Spending Score (1-100)'],
                    s=40, edgecolor='black', linewidth=0.3, c='deepskyblue', label='Cluster 2')
    ax[0,1].scatter(x=kms.cluster_centers_[0,0], y=kms.cluster_centers_[0,1],
                    s=120, c='yellow', edgecolor='black', linewidth=0.3)
    ax[0,1].set(xlim=(0,140), ylim=(0,100), xlabel='Annual Income', ylabel='Spending Score', title='Cluster 2')

    ax[1,0].scatter(x=clusters[clusters['Cluster_Prediction'] == 2]['Annual Income (k$)'],
                    y=clusters[clusters['Cluster_Prediction'] == 2]['Spending Score (1-100)'],
                    s=40, edgecolor='black', linewidth=0.2, c='Magenta', label='Cluster 3')
    ax[1,0].scatter(x=kms.cluster_centers_[2,0], y=kms.cluster_centers_[2,1],
                    s=120, c='yellow', edgecolor='black', linewidth=0.3)
    ax[1,0].set(xlim=(0,140), ylim=(0,100), xlabel='Annual Income', ylabel='Spending Score', title='Cluster 3')

    ax[1,1].scatter(x=clusters[clusters['Cluster_Prediction'] == 1]['Annual Income (k$)'],
                    y=clusters[clusters['Cluster_Prediction'] == 1]['Spending Score (1-100)'],
                    s=40, edgecolor='black', linewidth=0.3, c='red', label='Cluster 4')
    ax[1,1].scatter(x=kms.cluster_centers_[1,0], y=kms.cluster_centers_[1,1],
                    s=120, c='yellow', edgecolor='black', linewidth=0.3)
    ax[1,1].set(xlim=(0,140), ylim=(0,100), xlabel='Annual Income', ylabel='Spending Score', title='Cluster 4')

    ax[2,0].scatter(x=clusters[clusters['Cluster_Prediction'] == 3]['Annual Income (k$)'],
                    y=clusters[clusters['Cluster_Prediction'] == 3]['Spending Score (1-100)'],
                    s=40, edgecolor='black', linewidth=0.3, c='lime', label='Cluster 5')
    ax[2,0].scatter(x=kms.cluster_centers_[3,0], y=kms.cluster_centers_[3,1],
                    s=120, c='yellow', edgecolor='black', linewidth=0.3, label='Centroids')
    ax[2,0].set(xlim=(0,140), ylim=(0,100), xlabel='Annual Income', ylabel='Spending Score', title='Cluster 5')

    fig.delaxes(ax[2,1])
    fig.legend(loc='right')
    fig.suptitle('Individual Clusters')
    plt.show()


def predict():
    global kms
    if kms is None:
        messagebox.showerror("Error", "Please run clustering first.")
        return
    annual_income = simpledialog.askfloat("Annual Income", "Enter Annual Income (k$):")
    spending_score = simpledialog.askfloat("Spending Score", "Enter Spending Score (1-100):")
    # Predict the cluster
    cluster_prediction = kms.predict([[annual_income, spending_score]])
    cluster_result = cluster_prediction[0]

    if cluster_result == 0:
        result_text = (
            "The cluster result is '0'. It means 'Balanced Customers'. "
            "Earning high and spending less. We see that people have high income but low spending scores. "
            "Maybe these are the people who are unsatisfied or unhappy by the mall’s services. "
            "These can be the prime targets of the mall, as they have the potential to spend money. "
            "So, the mall authorities will try to add new facilities so that they can attract these people and can meet their needs."
        )
    elif cluster_result == 1:
        result_text = (
            "The cluster result is '1'. It means 'Pinch Penny Customers'. "
            "Earning high and spending less. We see that people have high income but low spending scores. "
            "Maybe these are the people who are unsatisfied or unhappy by the mall’s services. "
            "These can be the prime targets of the mall, as they have the potential to spend money. "
            "So, the mall authorities will try to add new facilities so that they can attract these people and can meet their needs."
        )
    elif cluster_result == 2:
        result_text = (
            "The cluster result is '2'. It means 'Normal Customers'. "
            "Customers are average in terms of earning and spending. An average consumer in terms of spending and annual income. "
            "We see that people have average income and an average spending score. "
            "These people will not be the prime targets of the shops or mall, but again they will be considered, "
            "and other data analysis techniques may be used to increase their spending score."
        )
    elif cluster_result == 3:
        result_text = (
            "The cluster result is '3'. It means 'Spenders'. "
            "This type of customer earns less but spends more. "
            "Annual income is less but spending is high, so they can also be treated as potential target customers. "
            "We can see that people have low income but higher spending scores. "
            "These are those people who, for some reason, love to buy products more often even though they have a low income. "
            "Maybe it’s because these people are more than satisfied with the mall services. "
            "The shops/malls might not target these people that effectively but still will not lose them."
        )
    elif cluster_result == 4:
        result_text = (
            "The cluster result is '4'. It means 'Target Customers'. "
            "Earning high and also spending high. Target customers. "
            "Annual income high as well as spending score is high, so a target consumer. "
            "We see that people have high income and high spending scores. "
            "This is the ideal case for the mall or shops as these people are the prime sources of profit. "
            "These people might be the regular customers of the mall and are convinced by the mall’s facilities."
        )
    else:
        result_text = "Error in cluster prediction."

    messagebox.showinfo("Cluster Prediction", result_text)



main = tk.Tk()
main.title("Customer Segmentation using K-means Clustering 1")
main.geometry("1600x1500")

font = ('times', 16, 'bold')
title = tk.Label(main, text='Customer Segmentation using K-means Clustering 1', font=("times"))
title.config(bg='Dark Blue', fg='white')
title.config(font=font)
title.config(height=3, width=105)
title.place(x=0, y=5)

font1 = ('times', 12, 'bold')
text = tk.Text(main, height=20, width=120)
scroll = tk.Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50, y=120)
text.config(font=font1)

font1 = ('times', 13, 'bold')
uploadButton = tk.Button(main, text="Upload Dataset", command=upload, bg="sky blue", width=15)
uploadButton.place(x=50, y=530)
uploadButton.config(font=font1)

pathlabel = tk.Label(main)
pathlabel.config(bg='DarkOrange1', fg='white')
pathlabel.config(font=font1)
pathlabel.place(x=250, y=500)

Gender = tk.Button(main, text="Gender", command=Gender, bg="light green", width=15)
Gender.place(x=450, y=530)
Gender.config(font=font1)

age = tk.Button(main, text="Age", command=age, bg="lightgrey", width=15)
age.place(x=50, y=580)
age.config(font=font1)

Age_Gender = tk.Button(main, text="Age_Gender", command=Age_Gender, bg="pink", width=15)
Age_Gender.place(x=250, y=580)
Age_Gender.config(font=font1)

Anual_income = tk.Button(main, text="Anual_income", command=Anual_income, bg="yellow", width=15)
Anual_income.place(x=450, y=580)
Anual_income.config(font=font1)

AnnualIncome_Gender = tk.Button(main, text="AnnualIncome_Gender", command=AnnualIncome_Gender, bg="lightgreen", width=15)
AnnualIncome_Gender.place(x=650, y=580)
AnnualIncome_Gender.config(font=font1)

Spending_Scores = tk.Button(main, text="Spending_Scores", command=Spending_Scores, bg="lightblue", width=15)
Spending_Scores.place(x=850, y=580)
Spending_Scores.config(font=font1)

cluster = tk.Button(main, text="cluster", command=cluster, bg="orange", width=15)
cluster.place(x=1050, y=580)
cluster.config(font=font1)

Cluster_graph = tk.Button(main, text="Cluster_graph", command=Cluster_graph, bg="lightgrey", width=15)
Cluster_graph.place(x=50, y=630)
Cluster_graph.config(font=font1)

predict_button = tk.Button(main, text="Prediction", command=predict, bg="orange", width=15)
predict_button.place(x=250, y=630)
predict_button.config(font=font1)

main.config(bg='#32d1a7')
main.mainloop()



