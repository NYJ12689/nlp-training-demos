import torch 
from torch.utils.data import Dataset
from transformers import AutoTokenizer

SEP="_!_"
def read_tnews(path):
    rows=[]
    with open(path,"rb")as f:
        for raw in f:
            try:
                line=raw.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    line=raw.decode("gbk")
                except UnicodeDecodeError:
                    continue
            parts=line.rstrip("\n").split(SEP)
            if len(parts)<4 or not parts[3].strip():
                continue
            rows.append({"text":parts[3].strip(),
                         "label_id":parts[1],
                         "keywords":parts[4].strip()if len(parts)>4 else""})
    return rows
train=read_tnews(r"D:\ing\train_3k.txt")
print(len(train))
print(train[0])
#把3000条数据的标签id全部抓进来，{}自动去重，得到15个不重复的
#排序，因为id是字符串，直接排序99会排到100后面，所以用int转成整数进行排序
ids=sorted({r["label_id"] for r in train},key=lambda x:int(x))
print("原始id:",ids)
#enumerate用来给每个id配一个序号，从0开始
#拼成字典:'100':0,'101':1
id2idx={lid:i for i,lid in enumerate(ids)}
print("类别数:",len(id2idx))
print(id2idx)
from collections import Counter
count=Counter(r["label_id"]for r in train)
print("每个类多少条:",count.most_common())

class TNewsDataset(Dataset):
    def __init__(self,rows,id2idx,tokenizer,max_len):
        self.texts=[]
        for r in rows:
            t=r["text"]
            if r["keywords"]:
                t=r["text"]+" "+r["keywords"].replace(","," ")  
            self.texts.append(t)
        self.labels=[]
        for r in rows:
            self.labels.append(id2idx[r["label_id"]])
        self.tokenizer=tokenizer
        self.max_len=max_len
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, i):
        enc=self.tokenizer(self.texts[i],padding="max_length",
                           truncation=True,max_length=self.max_len,
                           return_tensors="pt")
        return{"input_ids":enc["input_ids"].squeeze(0),
               "attention_mask":enc["attention_mask"].squeeze(0),
               "labels":torch.tensor(self.labels[i],dtype=torch.long)}

tok=AutoTokenizer.from_pretrained("bert-base-chinese",local_files_only=True)
ds=TNewsDataset(train,id2idx,tok,64)
print("数据集长度:",len(ds))
print("input_ids形状:",ds[0]["input_ids"].shape)
print("前15个id:",ds[0]["input_ids"][:15])
print("标签:",ds[0]["labels"],"对应类别:",ds.labels[0])        

#DataLoader
from torch.utils.data import DataLoader
train_loader=DataLoader(TNewsDataset(train,id2idx,tok,64),
                        batch_size=16,shuffle=True)
print("batch数:",len(train_loader))
for batch in train_loader:
    print("input_ids:",batch["input_ids"].shape)
    print("attention_mask:",batch["attention_mask"].shape)
    print("labels:",batch["labels"].shape,batch["labels"])
    break

from transformers import AutoModelForSequenceClassification
model=AutoModelForSequenceClassification.from_pretrained("bert-base-chinese",num_labels=len(id2idx),local_files_only=True)
out=model(**batch)
print("logits形状:",out.logits.shape)
print("loss:",round(out.loss.item(),4))

def evaluate(loader):
    model.eval()
    correct,total,ls=0,0,0
    with torch.no_grad():
        for batch in loader:
            out=model(**batch)
            ls+=out.loss.item()
            pred=out.logits.argmax(dim=1)
            correct+=(pred==batch["labels"]).sum().item()
            total+=batch["labels"].size(0)
    return correct/total,ls/len(loader)

dev=read_tnews(r"D:\ing\dev_1k.txt")
dev_loader=DataLoader(TNewsDataset(dev,id2idx,tok,64),batch_size=16)
test=read_tnews(r"D:\ing\test_1k.txt")
test_loader=DataLoader(TNewsDataset(test,id2idx,tok,64),batch_size=16)

import time
from transformers import get_linear_schedule_with_warmup
EPOCHS=3
optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
total_steps=len(train_loader)*EPOCHS
scheduler=get_linear_schedule_with_warmup(optimizer,
                                          num_warmup_steps=int(0.1*total_steps),
                                          num_training_steps=total_steps)
best_acc=0
t0=time.time()
for epoch in range(1,EPOCHS+1):
    model.train()
    run_loss=0
    for step,batch in enumerate(train_loader,1):
        optimizer.zero_grad()
        out=model(**batch)
        loss=out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        scheduler.step()
        run_loss+=loss.item()
        if step%50==0:
            print(f"ep{epoch} step{step}/{len(train_loader)} loss={loss.item():.4f} 用时{time.time()-t0:.0f}s")
    dev_acc,dev_loss=evaluate(dev_loader)
    print(f"=== ep{epoch} train_loss={run_loss/len(train_loader):.4f} dev_acc={dev_acc:.4f} dev_loss={dev_loss:.4f} ===")
    if dev_acc>best_acc:
        best_acc=dev_acc
        torch.save(model.state_dict(),"best_demo1.pt")
        print("    ↑ 当前最优，已保存")

model.load_state_dict(torch.load("best_demo1.pt"))
test_acc,_=evaluate(test_loader)
print(f"最终：best_dev_acc={best_acc:.4f}  test_acc={test_acc:.4f}")
