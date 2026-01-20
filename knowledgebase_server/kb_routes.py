# Description: 知识库管理API，使用硅基流动Embedding模型和本地FAISS向量存储库进行知识库的创建、删除、文件上传、文件删除、搜索等操作。
import os
import shutil
from typing import List

import jieba
from langchain_openai import OpenAIEmbeddings
from langchain.embeddings.base import Embeddings
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

from .loader.loader import data_loader
from langchain_core.documents import Document

try:
    from langchain_community.vectorstores import FAISS as FAISSVectorStore
except ImportError:
    FAISSVectorStore = None

try:
    from langchain_community.vectorstores import Chroma
except ImportError:
    Chroma = None

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from fastapi import HTTPException, APIRouter, Body, UploadFile, File, Form
from db_server.base import session
from db_server.knowledge_base_repository import add_kb_to_db, del_kb_from_db
from configs.setting import KB_DIR, FILE_STORAGE_DIR, embedding_model_path

kb_router = APIRouter(prefix="/knowledgebase", tags=["knowledge Bases Management"])

# 确保知识库目录存在
if not os.path.exists(KB_DIR):
    os.makedirs(KB_DIR)

# 创建一个嵌入对象（你可以根据需要调整）
class CustomEmbeddingModel(Embeddings):
    def __init__(self, model, model_name):
        self.model = model
        self.model_name = model_name

    def embed_documents(self, texts):
        return [self.model.client.create(model=self.model_name, input=text).data[0].embedding for text in texts]

    def embed_query(self, text):
        return self.model.client.create(model=self.model_name, input=text).data[0].embedding
embedding = OpenAIEmbeddings(
            api_key="sk-owhhdgwrwfgypztohkjlbtxlqlenlsxnvcfqwyiuhdisbjjx",
            base_url="https://api.siliconflow.cn/v1",
            )
embedding_model = CustomEmbeddingModel(embedding, "BAAI/bge-large-zh-v1.5")
# embedding_model = HuggingFaceEmbeddings(model_name=embedding_model_path)


def resolve_vector_backend():
    """选择可用的向量库，优先使用环境变量 KB_VECTOR_BACKEND 指定的值。"""
    preferred = os.getenv("KB_VECTOR_BACKEND", "auto").lower()

    if preferred in ("faiss", "faiss-cpu", "faiss-gpu"):
        if FAISSVectorStore:
            return "faiss"
        raise HTTPException(status_code=500, detail="FAISS 未安装，请先安装 faiss-cpu/faiss-gpu 或设置 KB_VECTOR_BACKEND=chroma")

    if preferred == "chroma":
        if Chroma:
            return "chroma"
        raise HTTPException(status_code=500, detail="Chroma 未安装，请 pip install chromadb 或移除 KB_VECTOR_BACKEND")

    if FAISSVectorStore:
        return "faiss"
    if Chroma:
        return "chroma"

    raise HTTPException(status_code=500, detail="未找到可用的向量库，请安装 faiss-cpu 或 chromadb")


def create_vector_store(kb_path: str, kb_name: str):
    backend = resolve_vector_backend()
    if backend == "faiss":
        try:
            vector_store = FAISSVectorStore.from_documents([Document(page_content="init", metadata={})],
                                                          embedding_model, normalize_L2=True)
        except ImportError as err:
            if Chroma:
                backend = "chroma"
            else:
                raise HTTPException(status_code=500, detail=f"FAISS 无法导入（缺少 DLL）。请安装 faiss-cpu/faiss-gpu 或安装 chromadb；原始错误: {err}")
        else:
            ids = list(vector_store.docstore._dict.keys())
            if ids:
                vector_store.delete(ids)
            vector_store.save_local(kb_path)
            return backend, vector_store

    # fallback 或主动选择 chroma
    # Chroma 需要目录路径，而非 .faiss 文件路径
    chroma_path = kb_path.replace(".faiss", ".chroma") if kb_path.endswith(".faiss") else kb_path
    vector_store = Chroma(collection_name=kb_name, embedding_function=embedding_model, persist_directory=chroma_path)
    return backend, vector_store


def load_vector_store(kb_path: str, kb_name: str):
    backend = resolve_vector_backend()
    if backend == "faiss":
        try:
            return backend, FAISSVectorStore.load_local(kb_path, embedding_model,
                                                       allow_dangerous_deserialization=True)
        except ImportError as err:
            if Chroma:
                backend = "chroma"
            else:
                raise HTTPException(status_code=500, detail=f"FAISS 无法导入（缺少 DLL）。请安装 faiss-cpu/faiss-gpu 或安装 chromadb；原始错误: {err}")

    # Chroma 需要目录路径
    chroma_path = kb_path.replace(".faiss", ".chroma") if kb_path.endswith(".faiss") else kb_path
    return backend, Chroma(collection_name=kb_name, embedding_function=embedding_model, persist_directory=chroma_path)


def persist_vector_store(backend: str, vector_store, kb_path: str):
    if backend == "faiss":
        vector_store.save_local(kb_path)
    # Chroma 会自动持久化，无需显式调用


def collect_documents(backend: str, vector_store) -> list:
    if backend == "faiss":
        return list(vector_store.docstore._dict.values())

    data = vector_store.get(include=["documents", "metadatas"])
    docs = []
    for doc, meta in zip(data.get("documents", []), data.get("metadatas", [])):
        if doc is None:
            continue
        docs.append(Document(page_content=doc, metadata=meta or {}))
    return docs


def delete_documents_by_source(backend: str, vector_store, file_path: str) -> list:
    target = file_path.lower()
    if backend == "faiss":
        ids = [k for k, v in vector_store.docstore._dict.items() if v.metadata.get("source", "").lower() == target]
        if ids:
            vector_store.delete(ids)
        return ids

    data = vector_store.get(include=["metadatas"])
    ids = [doc_id for doc_id, meta in zip(data.get("ids", []), data.get("metadatas", []))
           if (meta or {}).get("source", "").lower() == target]
    if ids:
        vector_store.delete(ids=ids)
    return ids


def kb_exists(kb_name: str) -> bool:
    """检查知识库是否存在（支持 FAISS 和 Chroma 后端）"""
    faiss_path = os.path.join(KB_DIR, f"{kb_name}.faiss")
    chroma_path = os.path.join(KB_DIR, f"{kb_name}.chroma")
    return os.path.exists(faiss_path) or os.path.exists(chroma_path)


# 创建知识库的API
@kb_router.post("/create_kb")
async def create_kb(
        kb_name: str = Body(..., description="知识库名称"),
        kb_info: str = Body("", description="知识库内容简介，用于Agent选择知识库。"),

):

    kb_path = os.path.join(KB_DIR, f"{kb_name}.faiss")

    # 检查知识库是否已经存在
    if os.path.exists(kb_path):
        raise HTTPException(status_code=400, detail="知识库已经存在")

    backend, vector_store = create_vector_store(kb_path, kb_name)

    # 保存空的知识库
    persist_vector_store(backend, vector_store, kb_path)

    add_kb_to_db(session, kb_name, kb_info)

    return {"message": f"知识库 '{kb_name}' 创建成功！"}


# 删除知识库的API
@kb_router.delete("/delete_kb")
async def delete_kb(kb_name: str):
    kb_path_faiss = os.path.join(KB_DIR, f"{kb_name}.faiss")
    kb_path_chroma = os.path.join(KB_DIR, f"{kb_name}.chroma")
    kb_files_path = os.path.join(FILE_STORAGE_DIR, kb_name)
    
    # 检查知识库是否存在
    if not kb_exists(kb_name):
        raise HTTPException(status_code=404, detail="Database not found")

    # 删除知识库（两种后端都尝试删除）
    if os.path.exists(kb_path_faiss):
        shutil.rmtree(kb_path_faiss)
    if os.path.exists(kb_path_chroma):
        shutil.rmtree(kb_path_chroma)
    # 删除知识库关联文件
    if os.path.exists(kb_files_path):
        shutil.rmtree(kb_files_path)

    del_kb_from_db(session, kb_name)

    return {"message": f"Database '{kb_name}' deleted successfully"}


# 列出所有知识库的API
@kb_router.get("/list_kbs")
async def list_kbs():
    kb_set = set()
    for f in os.listdir(KB_DIR):
        if f.endswith(".faiss"):
            kb_set.add(f)
        elif f.endswith(".chroma"):
            kb_set.add(f.replace(".chroma", ".faiss"))  # 统一显示为 .faiss 后缀
    return {"knowledgebases": sorted(list(kb_set))}


@kb_router.post("/upload_docs")
async def upload_docs(
        files: List[UploadFile] = File(...),
        kb_name: str = Form(..., description="知识库名称"),
        chunk_size: int = Form(128, description="知识库中单段文本最大长度"),
        chunk_overlap: int = Form(20, description="知识库中相邻文本重合长度"),
):
    kb_path = os.path.join(KB_DIR, f"{kb_name}.faiss")
    kb_file_storage_path = os.path.join(FILE_STORAGE_DIR, kb_name)

    if not kb_exists(kb_name):
        raise HTTPException(status_code=404, detail="Database not found")

    # 检查知识库对应的文件存储文件夹是否存在，不存在则创建
    os.makedirs(kb_file_storage_path, exist_ok=True)
    backend, vectorstore = load_vector_store(kb_path, kb_name)
    updated_file = []
    for file in files:
        # 将文件保存到对应知识库的文件夹中
        file_path = os.path.join(kb_file_storage_path, file.filename)
        file_content = file.file.read()

        with open(file_path, "wb") as f:
            f.write(file_content)

        # 解析文本文件内容并分割成小块
        loader = data_loader().get_loader(file_path)
        # 将文档加载为一个文档对象列表
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=[
            "\n\n",
            "\n",
            " ",
            ".",
            ",",
            "，",
            "。",
            ""
        ], )
        # 将文档分割为多个块
        chunks = text_splitter.split_documents(docs)

        # 将文件内容向量化并添加到知识库
        vectorstore.add_documents(chunks)

        updated_file.append(file.filename)
    
    # 所有文件处理完后统一保存
    persist_vector_store(backend, vectorstore, kb_path)

    return {"message": f"File '{updated_file}' added to database '{kb_name}' successfully"}


@kb_router.post("/delete_docs")
async def delete_docs(
        file_names: List[str] = Body(..., examples=[["test.txt"]]),
        kb_name: str = Body(..., description="知识库名称"),
):
    kb_path = os.path.join(KB_DIR, f"{kb_name}.faiss")
    kb_file_storage_path = os.path.join(FILE_STORAGE_DIR, kb_name)

    # 检查知识库是否存在
    if not kb_exists(kb_name):
        raise HTTPException(status_code=404, detail=f"知识库 {kb_name} 不存在")

    # 加载知识库
    backend, vector_store = load_vector_store(kb_path, kb_name)

    failed_files = {}
    success_files = []
    for file_name in file_names:
        file_path = os.path.join(kb_file_storage_path, file_name)
        # 检查文件是否存在
        if not os.path.exists(file_path):
            failed_files[file_name] = f"未找到文件 {file_name}"
            continue

        # 尝试删除文件
        try:
            os.remove(file_path)
            ids = delete_documents_by_source(backend, vector_store, file_path)
            if len(ids) > 0:
                success_files.append(file_name)
            else:
                failed_files[file_name] = f"文件 {file_name} 在向量存储中找不到"
        except Exception as e:
            failed_files[file_name] = str(e)

    # 保存更新后的向量存储
    try:
        persist_vector_store(backend, vector_store, kb_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存向量存储时出错: {str(e)}")

    response = {
        "success": success_files,
        "failed": failed_files
    }

    return response


@kb_router.post("/search_kb")
async def search_kb(
        kb_name: str = Body(..., description="知识库名称"),
        query: str = Body(..., description="问题")

):
    kb_path = os.path.join(KB_DIR, f"{kb_name}.faiss")

    if not kb_exists(kb_name):
        raise HTTPException(status_code=404, detail="Database not found")

    # 加载知识库
    backend, vector_store = load_vector_store(kb_path, kb_name)

    # 使用向量检索
    vector_retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    docs = collect_documents(backend, vector_store)

    # 尝试使用混合检索（向量 + BM25），如果失败则仅使用向量检索
    try:
        bm25_retriever = BM25Retriever.from_documents(
            docs,
            preprocess_func=jieba.lcut_for_search,
        )
        bm25_retriever.k = 2

        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever], weights=[0.5, 0.5]
        )
        contexts = ensemble_retriever.invoke(query)
    except (FileNotFoundError, Exception) as e:
        # jieba 字典缺失或其他错误，回退到仅使用向量检索
        print(f"BM25 初始化失败，仅使用向量检索: {e}")
        contexts = vector_retriever.invoke(query)

    contexts = {
        "results": [{"sources": context.metadata.get("source", ""), "page_contents": context.page_content} for context
                    in contexts],
    }
    return contexts
