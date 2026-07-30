import sys
import pandas as pd
import numpy as np
from damply import dirs
from transformers import pipeline
from transformers import AutoTokenizer, AutoModelForMaskedLM
from drug_embedders import ADC_Embedder
from typing import Tuple
from collections import defaultdict
import tqdm 

def fetch_antibody_sequences(
        data:pd.DataFrame,
        id:str) -> Tuple[str,str]:
    
    temp = data[data["ADCdb.Antibody.ID"]==id]
    heavy_chain = temp[ "ADCdb.Antibody.Heavy.Chain.Sequence"].values[0]
    light_chain = temp["ADCdb.Antibody.Light.Chain.Sequence"].values[0]

    return heavy_chain, light_chain


def fetch_SMILES(
        data:pd.DataFrame,
        id:str) ->str:
    
    temp = data[data["ADCdb.Payload.ID"]==id]
    
    SMILES = temp["ADCdb.Payload.Isomeric.SMILES"].values[0]
    return SMILES

    


metadata = pd.read_csv(
    dirs.RAWDATA / "colData.tsv", 
   
    usecols = ["ADCdb.ADC.ID","ADCdb.Antibody.ID",
               "ADCdb.Antibody.Name","ADCdb.Payload.ID","ADCdb.Payload.Name", 
               "ADCdb.Linker.ID", "ADCdb.Linker.Name"],
    
    sep = "\t")

antibody_data = pd.read_csv(
        
    dirs.RAWDATA / "antibody_metadata.tsv", 

    usecols=["ADCdb.Antibody.ID","ADCdb.Antibody.Name",
                "ADCdb.Antibody.Heavy.Chain.Sequence",
                "ADCdb.Antibody.Light.Chain.Sequence"],

    
    sep = "\t")

payload_data  = pd.read_csv(
    dirs.RAWDATA  / "payload_metadata.tsv",

    sep = "\t",

    usecols= ["ADCdb.Payload.ID","ADCdb.Payload.Isomeric.SMILES"]
    )


embedder = ADC_Embedder(join_ab_sequences=True)


ab_results = defaultdict(list)
pl_results = defaultdict(list)

for idx, row in (pbar:= tqdm.tqdm(metadata.iterrows(),total= metadata.shape[0])):
    adc_id = row["ADCdb.ADC.ID"]
    ab_id = row["ADCdb.Antibody.ID"]
    payload_id = row["ADCdb.Payload.ID"]
    pbar.set_description(f"Working on Payload {payload_id}")
    
    heavy_chain, light_chain = fetch_antibody_sequences(antibody_data,ab_id)
    smiles = fetch_SMILES(payload_data, payload_id)
    # print(smiles)
    missing_values = [isinstance(x,float) for x in [heavy_chain,light_chain,smiles]]
    if any(missing_values):
        continue
   
    ab_emb, pl_emb = embedder.embed_adc(heavy_chain, light_chain,smiles)
    ab_emb = list(ab_emb)
    pl_emb = list(pl_emb)
    ab_results['ADCdb.ADC.ID'].append(adc_id)
    ab_results['ADCdb.Antibody.ID'].append(ab_id)
    # print(pl_emb)
    for j in range(len(ab_emb)):
        ab_results[f"Emb-{j+1}"].append(ab_emb[j])
    

    pl_results["ADCdb.ADC.ID"].append(adc_id)
    pl_results['ADCdb.Payload.ID'].append(payload_id)
    for j in range(len(pl_emb)):
        pl_results[f"Emb-{j+1}"].append(pl_emb[j])



ab_results = pd.DataFrame(ab_results)
pl_results = pd.DataFrame(pl_results)

ab_results.to_csv(dirs.RESULTS / "antibody_embeddings.csv")
pl_results.to_csv(dirs.RESULTS / "payload_embeddings.csv")

_ab = ab_results.drop( labels = ['ADCdb.Antibody.ID'], axis=1)
_pl = pl_results.drop(labels = ['ADCdb.Payload.ID'],axis=1)
joint_embeddings = _ab.merge(_pl,on='ADCdb.ADC.ID')
colnames = [c for c in joint_embeddings.columns if c!="ADCdb.ADC.ID"]
colnames = [f"Emb-{j+1}" for j in range(len(colnames))]
joint_embeddings.columns = ["ADCdb.ADC.ID"]+colnames
joint_embeddings.to_csv(dirs.RESULTS / "joint_embeddings.csv")
