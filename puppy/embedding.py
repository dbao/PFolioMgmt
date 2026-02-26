import os
import io
import contextlib
from contextlib import contextmanager
import numpy as np
from typing import List, Union, Dict, Any
from langchain_community.embeddings import OpenAIEmbeddings

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore


@contextmanager
def _suppress_fds():
    """Suppress native/lib prints that bypass Python's sys.stdout/sys.stderr."""
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(saved_stdout_fd, 1)
        os.dup2(saved_stderr_fd, 2)
        os.close(saved_stdout_fd)
        os.close(saved_stderr_fd)
        os.close(devnull_fd)


class OpenAILongerThanContextEmb:
    """
    Embedding function with openai as embedding backend.
    If the input is larger than the context size, the input is split into chunks of size `chunk_size` and embedded separately.
    The final embedding is the average of the embeddings of the chunks.
    Details see: https://github.com/openai/openai-cookbook/blob/main/examples/Embedding_long_inputs.ipynb
    """

    def __init__(
        self,
        openai_api_key: Union[str, None] = None,
        embedding_model: str = "text-embedding-ada-002",
        chunk_size: int = 5000,
        verbose: bool = False,
    ) -> None:
        """
        Initializes the Embedding object.

        Args:
            openai_api_key (str): The API key for OpenAI.
            embedding_model (str, optional): The model to use for embedding. Defaults to "text-embedding-ada-002".
            chunk_size (int, optional): The maximum number of token to send to openai embedding model at one time. Defaults to 5000.
            verbose (bool, optional): Whether to show progress bar during embedding. Defaults to False.

        Returns:
            None
        """
        self.openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self.emb_model = OpenAIEmbeddings(
            model=embedding_model,
            api_key=openai_api_key or os.environ.get("OPENAI_API_KEY"),
            chunk_size=chunk_size,
            show_progress_bar=verbose,
        )

    def _emb(self, text: Union[List[str], str]) -> List[List[float]]:
        """
        Asynchronously performs embedding on a list of text.

        This method calls the `aembed_documents` method of the `emb_model` object to embed the input text.

        Args:
            self: The instance of the class.
            text (List[str]): A list of text to be embedded.

        Returns:
            List[List[float]]: The embeddings of the input text as a list of lists of floats.

        """
        if isinstance(text, str):
            text = [text]
        return self.emb_model.embed_documents(texts=text, chunk_size=None)

    def __call__(self, text: Union[List[str], str]) -> np.ndarray:
        """
        Performs embedding on a list of text.

        This method calls the `_emb` method to asynchronously embed the input text using the `emb_model` object.

        Args:
            self: The instance of the class.
            text (List[str]): A list of text to be embedded.

        Returns:
            np.array: The embedding of the input text as a NumPy array.

        """
        return np.array(self._emb(text)).astype("float32")

    def get_embedding_dimension(self):
        """
        Returns the dimension of the embedding.

        This method checks the value of `self.emb_model.model` and returns the corresponding embedding dimension. If the model is not implemented, a `NotImplementedError` is raised.

        Args:
            self: The instance of the class.

        Returns:
            int: The dimension of the embedding.

        Raises:
            NotImplementedError: Raised when the embedding dimension for the specified model is not implemented.

        """
        match self.emb_model.model:
            case "text-embedding-ada-002":
                return 1536
            case _:
                raise NotImplementedError(
                    f"Embedding dimension for model {self.emb_model.model} not implemented"
                )


class LocalHFEmb:
    """
    Local HuggingFace embedding backend (e.g., BGE).
    """
    _MODEL_CACHE: Dict[tuple[str, Union[str, None]], Any] = {}

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: Union[str, None] = None,
        normalize_embeddings: bool = True,
        **_: Any,
    ) -> None:
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required for local embeddings. "
                "Install with `pip install sentence-transformers`."
        )
        # Treat empty string as None to let HF auto-select device
        if device == "":
            device = None
        cache_key = (model_name, device)
        if cache_key not in self._MODEL_CACHE:
            # Silence loader chatter emitted directly to stdout/stderr during HF
            # model initialization; keep runtime behavior unchanged.
            sink = io.StringIO()
            with (
                contextlib.redirect_stdout(sink),
                contextlib.redirect_stderr(sink),
                _suppress_fds(),
            ):
                self._MODEL_CACHE[cache_key] = SentenceTransformer(
                    model_name, device=device
                )
        self.model = self._MODEL_CACHE[cache_key]
        self.normalize = normalize_embeddings

    def __call__(self, text: Union[List[str], str]) -> np.ndarray:
        if isinstance(text, str):
            text = [text]
        emb = self.model.encode(
            text, normalize_embeddings=self.normalize, convert_to_numpy=True
        )
        return emb.astype("float32")

    def get_embedding_dimension(self):
        return self.model.get_sentence_embedding_dimension()


def build_embedding_func(config: Dict[str, Any]):
    backend = config.get("backend", "openai").lower()
    if backend == "openai":
        return OpenAILongerThanContextEmb(**config)
    if backend == "hf":
        return LocalHFEmb(**config)
    raise ValueError(f"Unsupported embedding backend: {backend}")
