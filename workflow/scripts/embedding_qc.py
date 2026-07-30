from sklearn.model_selection import train_test_split, GridSearchCV
import umap
import pandas as pd
from damply import dirs
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeClassifierCV, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.model_selection import StratifiedKFold,KFold
from sklearn.metrics import accuracy_score,balanced_accuracy_score
from collections import defaultdict
sclr = StandardScaler()
fitter = umap.UMAP()






meta = pd.read_csv(dirs.RAWDATA / "colData.tsv",sep="\t",usecols=["ADCdb.ADC.ID","ADCdb.ADC.Therapeutic.Target.Full.Name"])

meta = meta.dropna(subset=["ADCdb.ADC.Therapeutic.Target.Full.Name"])



seed = 1234

adc_embs = pd.read_csv(dirs.RESULTS / "joint_embeddings.csv",index_col=0)
adc_embs = adc_embs.merge(meta, on = "ADCdb.ADC.ID")
problem_name = "DNA-directed RNA polymerase II subunit RPB2; DNA-directed RNA polymerase III subunit RPC7"
new_name = "DNA-directed RNA polymerase II subunit RPB2;\nDNA-directed RNA polymerase III subunit RPC7"


adc_embs["ADCdb.ADC.Therapeutic.Target.Full.Name"] = [x  if x!= problem_name else new_name for x in adc_embs["ADCdb.ADC.Therapeutic.Target.Full.Name"]]
# adc_embs = adc_embs[adc_embs["ADCdb.ADC.Therapeutic.Target.Full.Name"]!=problem_name]


target_counts = pd.DataFrame(adc_embs["ADCdb.ADC.Therapeutic.Target.Full.Name"].value_counts()).reset_index()
target_counts.columns = ['Target','Count']


plt.figure(figsize=(10, 6))
sns.barplot(target_counts, y='Target',x='Count')
plt.title("Frequency of Each Target Name Listed in ADCDb")
plt.tight_layout()
plt.savefig(dirs.RESULTS / "target_counts.png")
plt.close()
# print(adc_embs.shape)


embeddings = adc_embs[[c for c in adc_embs.columns if c[:3]=='Emb']]
U = fitter.fit_transform(embeddings.values)

U = sclr.fit_transform(U)
plot_df = pd.DataFrame({'UMAP-1':U[:,0], 
                        'UMAP-2':U[:,1],
                        'Target':adc_embs["ADCdb.ADC.Therapeutic.Target.Full.Name"].values})
plt.figure(figsize=(10, 6))
ax = sns.scatterplot(plot_df,x='UMAP-1',y='UMAP-2',hue= 'Target',legend=True)
sns.move_legend(ax,"upper left", bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig(dirs.RESULTS / "adc_embedding_umap.png")
plt.close()


plot_df = plot_df[~(plot_df["Target"].isin(["Microtubule"]))]
plt.figure(figsize=(10, 6))
ax = sns.scatterplot(plot_df,x='UMAP-1',y='UMAP-2',hue= 'Target',legend=True)
sns.move_legend(ax,"upper left", bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig(dirs.RESULTS / "adc_embedding_umap_no_microtubule.png")
plt.close()

class_map = {"Microtubule":1,"DNA topoisomerase 1":2,"Human Deoxyribonucleic acid":3}
classifier_data = adc_embs[adc_embs["ADCdb.ADC.Therapeutic.Target.Full.Name"].isin(["Microtubule","DNA topoisomerase 1","Human Deoxyribonucleic acid"])]
classifier_data['Y'] = [class_map[x] for x in classifier_data["ADCdb.ADC.Therapeutic.Target.Full.Name"]]
X = classifier_data[[c for c in classifier_data.columns if c[:3]=='Emb']].values
y = classifier_data['Y'].values


# rs =np.random.RandomState(seed=seed)
# np.random.seed(seed)
splitter = KFold(n_splits=5,shuffle=True,random_state=1234)

res = defaultdict(list)
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}


for i, (train_index, test_index) in enumerate(splitter.split(X, y)):
    X_train, y_train = X[train_index,:],y[train_index]
    X_test, y_test = X[test_index,:], y[test_index]
    for name, model in zip(['Logistic Regression', 'Ridge Classifier','Random Forest'],[LogisticRegressionCV(), RidgeClassifierCV(), RandomForestClassifier(random_state=1234)]):

        if name == "Random Forest":
            grid_search = GridSearchCV(
                estimator=model, 
                param_grid=param_grid, 
                cv=5, 
                scoring='accuracy', 
                n_jobs=-1, 
                verbose=1
            )
            grid_search.fit(X_train, y_train)
            preds = grid_search.predict(X_test)
            acc = balanced_accuracy_score(y_test,preds)
            res['Model'].append(name)
            res['Fold'].append(i)
            res['Balanced Accuracy'].append(acc)
        else:
            model.fit(X_train,y_train)
            preds = model.predict(X_test)
            print(preds)
            acc = balanced_accuracy_score(y_test,preds)
            res['Model'].append(name)
            res['Fold'].append(i)
            res['Balanced Accuracy'].append(acc)


res = pd.DataFrame(res)
res = res[['Model','Balanced Accuracy']].groupby(['Model']).mean()
sns.barplot(res,x="Model",y="Balanced Accuracy")
plt.title("Median Balanced Accuracy Across 5 Folds")
plt.savefig(dirs.RESULTS / "classifier_performance.png")
plt.close()
    

