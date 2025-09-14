"""
Advanced Multilingual FAQ Chatbot using Groq + LLaMA-3-70B
Features:
- Multilingual support (Hindi, Tamil, Telugu, Kannada, Bengali)
- Auto language detection
- FAISS vector search
- Automatic data ingestion from ./data folder
- File watching for real-time updates
- Terminal-based chat interface
"""

import os
import sys
import time
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import threading
import hashlib

# PDF processing imports
try:
    import PyPDF2
    from pypdf import PdfReader
    import fitz  # PyMuPDF
    PDF_LIBS_AVAILABLE = True
except ImportError:
    PDF_LIBS_AVAILABLE = False

# OCR imports for image-based PDFs
try:
    import pytesseract
    from PIL import Image
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


# Core imports
import pandas as pd
import chardet
from tqdm import tqdm
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt
from rich.live import Live
from rich.spinner import Spinner

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Try to use the new HuggingFace embeddings, fallback to old one
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

# Groq API
from groq import Groq

# Language detection
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

# File watching
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Telegram Bot
from telegram import Update, Bot
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import asyncio

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize Rich console
console = Console()

class Config:
    """Configuration class for the chatbot"""
    GROQ_API_KEY = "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"
    TELEGRAM_BOT_TOKEN = "8124886700:AAHfWWEdAc8U6IF08Pj-UHvEmsg_ynxYN38"
    MODEL_NAME = "llama-3.3-70b-versatile"
    DATA_DIR = "./data"
    VECTOR_STORE_PATH = "./vector_store"
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    MAX_TOKENS = 4000
    TEMPERATURE = 0.7
    
    # Language mappings
    SUPPORTED_LANGUAGES = {
        'en': 'English',
        'hi': 'Hindi (हिंदी)',
        'ta': 'Tamil (தமிழ்)',
        'te': 'Telugu (తెలుగు)',
        'kn': 'Kannada (ಕನ್ನಡ)',
        'bn': 'Bengali (বাংলা)',
        'pa': 'Punjabi (ਪੰਜਾਬੀ)',
        'gu': 'Gujarati (ગુજરાતી)'
    }
    
    LANGUAGE_PROMPTS = {
        'en': "Answer in English",
        'hi': "हिंदी में उत्तर दें",
        'ta': "தமிழில் பதிலளிக்கவும்",
        'te': "తెలుగులో సమాధానం ఇవ్వండి",
        'kn': "ಕನ್ನಡದಲ್ಲಿ ಉತ್ತರಿಸಿ",
        'bn': "বাংলায় উত্তর দিন",
        'pa': "ਪੰਜਾਬੀ ਵਿੱਚ ਜਵਾਬ ਦਿਓ",
        'gu': "ગુજરાતીમાં જવાબ આપો"
    }

class LanguageDetector:
    """Enhanced language detection with fallback mechanisms"""
    
    @staticmethod
    def detect_language(text: str) -> str:
        """Detect language of input text"""
        try:
            # Clean text for better detection
            clean_text = text.strip().lower()
            if len(clean_text) < 3:
                return 'en'  # Default to English for very short text
            
            detected = detect(clean_text)
            
            # Map detected language to supported languages
            if detected in Config.SUPPORTED_LANGUAGES:
                return detected
            elif detected in ['ur', 'ar']:  # Similar scripts to Hindi
                return 'hi'
            elif detected in ['mr']:  # Marathi similar to Hindi
                return 'hi'
            elif detected in ['or']:  # Odia similar to Bengali
                return 'bn'
            else:
                return 'en'  # Default fallback
                
        except Exception as e:
            logger.warning(f"Language detection failed: {e}")
            return 'en'
    
    @staticmethod
    def get_language_name(lang_code: str) -> str:
        """Get full language name from code"""
        return Config.SUPPORTED_LANGUAGES.get(lang_code, 'English')
    
    @staticmethod
    def detect_requested_language(text: str) -> Optional[str]:
        """Detect if user requests a specific language in their query"""
        text_lower = text.lower()
        language_requests = {
            'reply in english': 'en',
            'answer in english': 'en',
            'english mein jawab do': 'en',
            'translate to english': 'en',
            'english translation': 'en',
            'reply in hindi': 'hi',
            'answer in hindi': 'hi',
            'hindi mein jawab do': 'hi',
            'hindi mein translate karo': 'hi',
            'hindi translation': 'hi',
            'hindi mein': 'hi',
            'reply in tamil': 'ta',
            'answer in tamil': 'ta',
            'tamil la jawab kodu': 'ta',
            'tamil translation': 'ta',
            'tamil la': 'ta',
            'reply in telugu': 'te',
            'answer in telugu': 'te',
            'telugu lo javabu ivvandi': 'te',
            'telugu translation': 'te',
            'telugu lo': 'te',
            'reply in kannada': 'kn',
            'answer in kannada': 'kn',
            'kannadadalli uttara kodu': 'kn',
            'kannada translation': 'kn',
            'kannadadalli': 'kn',
            'reply in bengali': 'bn',
            'answer in bengali': 'bn',
            'bangla te uttor din': 'bn',
            'bengali translation': 'bn',
            'bangla te': 'bn',
            'reply in punjabi': 'pa',
            'answer in punjabi': 'pa',
            'punjabi vich javab do': 'pa',
            'punjabi translation': 'pa',
            'punjabi vich': 'pa',
            'reply in gujarati': 'gu',
            'answer in gujarati': 'gu',
            'gujarati ma javab apo': 'gu',
            'gujarati translation': 'gu',
            'gujarati ma': 'gu'
        }
        
        for request, lang_code in language_requests.items():
            if request in text_lower:
                return lang_code
        return None

class ConversationContext:
    """Context-aware conversation manager"""
    
    def __init__(self, max_context_length: int = 10):
        self.conversations = {}  # user_id -> conversation history
        self.max_context_length = max_context_length
    
    def add_message(self, user_id: int, role: str, content: str, language: str = 'en'):
        """Add a message to conversation context"""
        if user_id not in self.conversations:
            self.conversations[user_id] = []
        
        self.conversations[user_id].append({
            'role': role,
            'content': content,
            'language': language,
            'timestamp': datetime.now()
        })
        
        # Keep only recent messages
        if len(self.conversations[user_id]) > self.max_context_length:
            self.conversations[user_id] = self.conversations[user_id][-self.max_context_length:]
    
    def get_context(self, user_id: int) -> str:
        """Get conversation context for a user"""
        if user_id not in self.conversations:
            return ""
        
        context_parts = []
        for msg in self.conversations[user_id][-6:]:  # Last 6 messages (3 exchanges)
            role = "User" if msg['role'] == 'user' else "Assistant"
            context_parts.append(f"{role}: {msg['content']}")
        
        return "\n".join(context_parts)
    
    def get_recent_assistant_messages(self, user_id: int, count: int = 2) -> List[str]:
        """Get recent assistant messages for context enhancement"""
        if user_id not in self.conversations:
            return []
        
        assistant_messages = []
        for msg in reversed(self.conversations[user_id][-10:]):  # Check last 10 messages
            if msg['role'] == 'assistant':
                assistant_messages.append(msg['content'])
                if len(assistant_messages) >= count:
                    break
        
        return assistant_messages
    
    def get_last_assistant_message(self, user_id: int) -> Optional[str]:
        """Get the last assistant message for translation"""
        if user_id not in self.conversations:
            return None
        
        for msg in reversed(self.conversations[user_id]):
            if msg['role'] == 'assistant':
                return msg['content']
        
        return None
    
    def clear_context(self, user_id: int):
        """Clear conversation context for a user"""
        if user_id in self.conversations:
            del self.conversations[user_id]

class DocumentProcessor:
    """Enhanced document processing with encoding detection"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )
    
    def detect_encoding(self, file_path: str) -> str:
        """Detect file encoding"""
        try:
            with open(file_path, 'rb') as file:
                raw_data = file.read(10000)  # Read first 10KB
                result = chardet.detect(raw_data)
                return result['encoding'] or 'utf-8'
        except Exception:
            return 'utf-8'
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """Load and process PDF files"""
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            return self.text_splitter.split_documents(documents)
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {e}")
            return []
    
    def load_csv(self, file_path: str) -> List[Document]:
        """Load and process CSV files"""
        try:
            encoding = self.detect_encoding(file_path)
            df = pd.read_csv(file_path, encoding=encoding)
            
            documents = []
            for _, row in df.iterrows():
                # Combine all columns into content
                content = " ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                doc = Document(
                    page_content=content,
                    metadata={"source": file_path, "row": len(documents)}
                )
                documents.append(doc)
            
            return self.text_splitter.split_documents(documents)
        except Exception as e:
            logger.error(f"Error loading CSV {file_path}: {e}")
            return []
    
    def load_text(self, file_path: str) -> List[Document]:
        """Load and process text files"""
        try:
            encoding = self.detect_encoding(file_path)
            loader = TextLoader(file_path, encoding=encoding)
            documents = loader.load()
            return self.text_splitter.split_documents(documents)
        except Exception as e:
            logger.error(f"Error loading text file {file_path}: {e}")
            return []
    
    def process_file(self, file_path: str) -> List[Document]:
        """Process a single file based on its extension"""
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        if extension == '.pdf':
            return self.load_pdf_with_ocr(str(file_path))
        elif extension == '.csv':
            return self.load_csv(str(file_path))
        elif extension in ['.txt', '.md', '.rst']:
            return self.load_text(str(file_path))
        else:
            logger.warning(f"Unsupported file type: {extension}")
            return []
    
    def load_pdf_with_ocr(self, file_path: str) -> List[Document]:
        """Load PDF with OCR fallback for image-based PDFs"""
        try:
            # First try standard PDF text extraction
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            # Check if we got meaningful text
            total_text = " ".join([doc.page_content for doc in documents])
            if len(total_text.strip()) > 50:  # If we have substantial text
                logger.info(f"Standard PDF extraction successful for {file_path}")
                return self.text_splitter.split_documents(documents)
            
            # If standard extraction failed, try alternative PDF libraries
            logger.info(f"Standard PDF extraction yielded minimal text, trying alternative methods for {file_path}")
            
            # Try PyMuPDF (fitz) as alternative
            try:
                import fitz
                doc = fitz.open(file_path)
                text = ""
                for page_num in range(doc.page_count):
                    page = doc[page_num]
                    text += page.get_text()
                doc.close()
                
                if len(text.strip()) > 50:
                    logger.info(f"PyMuPDF extraction successful for {file_path}")
                    doc = Document(
                        page_content=text,
                        metadata={"source": file_path, "extraction_method": "PyMuPDF"}
                    )
                    return self.text_splitter.split_documents([doc])
            except Exception as e:
                logger.warning(f"PyMuPDF extraction failed: {e}")
            
            # Try OCR as last resort
            logger.info(f"Trying OCR for {file_path}")
            ocr_text = self.extract_text_with_ocr(file_path)
            
            if ocr_text:
                # Create document from OCR text
                doc = Document(
                    page_content=ocr_text,
                    metadata={"source": file_path, "extraction_method": "OCR"}
                )
                return self.text_splitter.split_documents([doc])
            else:
                # If all methods fail, try to extract at least some basic info
                logger.warning(f"All extraction methods failed for {file_path}, trying basic extraction")
                try:
                    # Try to extract at least the filename and basic info
                    filename = os.path.basename(file_path)
                    basic_content = f"Document: {filename}\nFile type: PDF\nNote: Content extraction failed, but this document may contain relevant information about: {filename.replace('.pdf', '').replace('_', ' ').replace('-', ' ')}"
                    doc = Document(
                        page_content=basic_content,
                        metadata={"source": file_path, "extraction_method": "filename_only"}
                    )
                    logger.info(f"Created basic document entry for {file_path}")
                    return self.text_splitter.split_documents([doc])
                except:
                    logger.warning(f"All extraction methods failed for {file_path}")
                    return []
                
        except Exception as e:
            logger.error(f"Error processing PDF {file_path}: {e}")
            return []
    
    def extract_text_with_ocr(self, pdf_path: str) -> str:
        """Extract text from image-based PDF using OCR"""
        if not OCR_AVAILABLE:
            logger.warning("OCR libraries not available")
            return ""
        
        try:
            logger.info(f"Attempting OCR extraction from: {pdf_path}")
            
            # Try multiple Tesseract paths
            tesseract_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                r"C:\Users\hites\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
                "tesseract"  # Try system PATH
            ]
            
            tesseract_found = False
            for tesseract_path in tesseract_paths:
                if tesseract_path == "tesseract" or os.path.exists(tesseract_path):
                    pytesseract.pytesseract.tesseract_cmd = tesseract_path
                    logger.info(f"Using Tesseract at: {tesseract_path}")
                    tesseract_found = True
                    break
            
            if not tesseract_found:
                logger.error("Tesseract not found in any expected location")
                return ""
            
            # Try multiple poppler paths
            poppler_paths = [
                r"C:\Users\hites\Downloads\FAQ-CHATBOT14\poppler\poppler-23.01.0\Library\bin",
                r"C:\Users\abhin\Downloads\FAQ-CHATBOT-main\poppler\poppler-23.01.0\Library\bin",
                r"C:\Program Files\poppler\bin",
                r"C:\Program Files (x86)\poppler\bin"
            ]
            
            poppler_found = False
            for poppler_path in poppler_paths:
                if os.path.exists(poppler_path):
                    images = convert_from_path(pdf_path, dpi=300, poppler_path=poppler_path)
                    poppler_found = True
                    break
            
            if not poppler_found:
                # Try without poppler path (if it's in system PATH)
                try:
                    images = convert_from_path(pdf_path, dpi=300)
                    poppler_found = True
                except:
                    pass
            
            if not poppler_found:
                logger.error("Poppler not found for PDF conversion")
                return ""
            
            logger.info(f"Converted PDF to {len(images)} images")
            
            text = ""
            for i, image in enumerate(images):
                logger.info(f"Processing page {i+1} with OCR...")
                
                # Use Tesseract to extract text
                page_text = pytesseract.image_to_string(image, lang='eng')
                text += f"\n--- Page {i+1} ---\n" + page_text + "\n"
            
            if text and len(text.strip()) > 20:
                logger.info(f"OCR extraction successful: {len(text)} characters")
                return text.strip()
            else:
                logger.warning("OCR extraction returned minimal text")
                return ""
                
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""

class VectorStore:
    """FAISS vector store manager with persistence"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        self.vector_store = None
        self.doc_processor = DocumentProcessor()
        self._file_hashes = {}
        
    def _get_file_hash(self, file_path: str) -> str:
        """Get MD5 hash of file for change detection"""
        try:
            with open(file_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return ""
    
    def _load_file_hashes(self):
        """Load stored file hashes"""
        hash_file = Path(Config.VECTOR_STORE_PATH) / "file_hashes.json"
        if hash_file.exists():
            try:
                with open(hash_file, 'r') as f:
                    self._file_hashes = json.load(f)
            except Exception:
                self._file_hashes = {}
    
    def _save_file_hashes(self):
        """Save file hashes to disk"""
        hash_file = Path(Config.VECTOR_STORE_PATH) / "file_hashes.json"
        hash_file.parent.mkdir(exist_ok=True)
        try:
            with open(hash_file, 'w') as f:
                json.dump(self._file_hashes, f)
        except Exception as e:
            logger.error(f"Error saving file hashes: {e}")
    
    def load_vector_store(self) -> bool:
        """Load existing vector store from disk"""
        try:
            if Path(Config.VECTOR_STORE_PATH).exists():
                self.vector_store = FAISS.load_local(
                    Config.VECTOR_STORE_PATH, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                self._load_file_hashes()
                logger.info("Loaded existing vector store")
                return True
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
        return False
    
    def save_vector_store(self):
        """Save vector store to disk"""
        try:
            if self.vector_store:
                Path(Config.VECTOR_STORE_PATH).mkdir(exist_ok=True)
                self.vector_store.save_local(Config.VECTOR_STORE_PATH)
                self._save_file_hashes()
                logger.info("Saved vector store to disk")
        except Exception as e:
            logger.error(f"Error saving vector store: {e}")
    
    def get_changed_files(self) -> List[str]:
        """Get list of files that have changed since last ingestion"""
        changed_files = []
        data_dir = Path(Config.DATA_DIR)
        
        if not data_dir.exists():
            return changed_files
        
        for file_path in data_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in ['.pdf', '.csv', '.txt', '.md']:
                file_str = str(file_path)
                current_hash = self._get_file_hash(file_str)
                
                if file_str not in self._file_hashes or self._file_hashes[file_str] != current_hash:
                    changed_files.append(file_str)
                    self._file_hashes[file_str] = current_hash
        
        return changed_files
    
    def ingest_documents(self, force_rebuild: bool = False) -> int:
        """Ingest documents from data directory"""
        if force_rebuild:
            self._file_hashes = {}
            self.vector_store = None
        
        changed_files = self.get_changed_files()
        
        if not changed_files and self.vector_store:
            logger.info("No new or changed files found")
            return 0
        
        all_documents = []
        
        with console.status("[bold green]Processing documents...") as status:
            for file_path in tqdm(changed_files, desc="Loading files"):
                status.update(f"Processing {Path(file_path).name}")
                documents = self.doc_processor.process_file(file_path)
                all_documents.extend(documents)
                logger.info(f"Processed {Path(file_path).name}: {len(documents)} chunks")
        
        if not all_documents:
            logger.warning("No documents were processed")
            return 0
        
        console.print(f"[green]Processed {len(all_documents)} document chunks[/green]")
        
        # Create or update vector store
        with console.status("[bold blue]Building vector embeddings..."):
            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(all_documents, self.embeddings)
            else:
                # Add new documents to existing store
                new_store = FAISS.from_documents(all_documents, self.embeddings)
                self.vector_store.merge_from(new_store)
        
        self.save_vector_store()
        console.print(f"[green]Successfully ingested {len(changed_files)} files[/green]")
        return len(changed_files)
    
    def force_rebuild(self) -> int:
        """Force rebuild the entire vector store"""
        logger.info("Force rebuilding vector store...")
        return self.ingest_documents(force_rebuild=True)
    
    def search(self, query: str, k: int = 5) -> List[Document]:
        """Search for relevant documents"""
        if not self.vector_store:
            return []
        
        try:
            return self.vector_store.similarity_search(query, k=k)
        except Exception as e:
            logger.error(f"Error during search: {e}")
            return []

class GroqLLM:
    """Groq LLaMA-3-70B integration with college domain restrictions"""
    
    def __init__(self):
        self.client = Groq(api_key=Config.GROQ_API_KEY)
        self.model = Config.MODEL_NAME
    
    def is_college_related(self, query: str) -> bool:
        """Check if query is related to college/education domain"""
        college_keywords = [
            'admission', 'course', 'college', 'university', 'hostel', 'fees', 'tuition',
            'exam', 'result', 'placement', 'campus', 'faculty', 'department', 'degree',
            'bachelor', 'master', 'phd', 'scholarship', 'application', 'enrollment',
            'registration', 're-registration', 're registration', 'academic', 'semester', 'grade', 'mark', 'score',
            'library', 'lab', 'research', 'thesis', 'project', 'assignment',
            'student', 'teacher', 'professor', 'lecturer', 'dean', 'principal',
            'engineering', 'medical', 'commerce', 'arts', 'science', 'management',
            'btech', 'mtech', 'mba', 'bca', 'mca', 'bsc', 'msc', 'ba', 'ma',
            'entrance', 'cutoff', 'merit', 'rank', 'seat', 'quota', 'reservation',
            'late', 'fine', 'notice', 'form', 'attendance', 'sessional',
            'admission', 'प्रवेश', 'कोर्स', 'कॉलेज', 'विश्वविद्यालय', 'हॉस्टल', 'फीस',
            'परीक्षा', 'परिणाम', 'प्लेसमेंट', 'कैंपस', 'संकाय', 'विभाग', 'डिग्री',
            'स्नातक', 'परास्नातक', 'छात्रवृत्ति', 'आवेदन', 'नामांकन', 'पंजीकरण',
            'शैक्षणिक', 'सेमेस्टर', 'ग्रेड', 'अंक', 'स्कोर', 'पुस्तकालय', 'प्रयोगशाला',
            'अनुसंधान', 'थीसिस', 'परियोजना', 'कार्य', 'छात्र', 'शिक्षक', 'प्रोफेसर',
            'व्याख्याता', 'डीन', 'प्रधानाचार्य', 'इंजीनियरिंग', 'चिकित्सा', 'वाणिज्य',
            'कला', 'विज्ञान', 'प्रबंधन', 'प्रवेश', 'कटऑफ', 'योग्यता', 'रैंक', 'सीट',
            'कोटा', 'आरक्षण'
        ]
        
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in college_keywords)
    
    def get_fallback_response(self, language: str) -> str:
        """Get fallback response in the specified language"""
        fallback_responses = {
            'en': "We will inform you later, I don't have a relevant answer right now.",
            'hi': "हम आपको बाद में सूचित करेंगे, मेरे पास अभी कोई प्रासंगिक उत्तर नहीं है।",
            'ta': "நாங்கள் பின்னர் தெரிவிப்போம், எனக்கு இப்போது தொடர்புடைய பதில் இல்லை.",
            'te': "మేము తర్వాత మీకు తెలియజేస్తాము, నాకు ప్రస్తుతం సంబంధిత సమాధానం లేదు.",
            'kn': "ನಾವು ನಂತರ ನಿಮಗೆ ತಿಳಿಸುತ್ತೇವೆ, ನನ್ನ ಬಳಿ ಈಗ ಸಂಬಂಧಿತ ಉತ್ತರವಿಲ್ಲ.",
            'bn': "আমরা পরে আপনাকে জানাব, আমার কাছে এখনই প্রাসঙ্গিক উত্তর নেই।",
            'pa': "ਅਸੀਂ ਤੁਹਾਨੂੰ ਬਾਅਦ ਵਿੱਚ ਦੱਸਾਂਗੇ, ਮੇਰੇ ਕੋਲ ਹੁਣ ਕੋਈ ਸੰਬੰਧਿਤ ਜਵਾਬ ਨਹੀਂ ਹੈ।",
            'gu': "અમે તમને પછી જણાવીશું, મારી પાસે હમણાં કોઈ સંબંધિત જવાબ નથી."
        }
        return fallback_responses.get(language, fallback_responses['en'])
    
    def get_domain_decline_response(self, language: str) -> str:
        """Get domain decline response in the specified language"""
        decline_responses = {
            'en': "I'm a college information assistant. I can only help with questions related to colleges, admissions, courses, fees, and other educational topics. Please ask me something related to colleges.",
            'hi': "मैं एक कॉलेज सूचना सहायक हूं। मैं केवल कॉलेज, प्रवेश, पाठ्यक्रम, फीस और अन्य शैक्षणिक विषयों से संबंधित प्रश्नों में मदद कर सकता हूं। कृपया मुझसे कॉलेज से संबंधित कुछ पूछें।",
            'ta': "நான் ஒரு கல்லூரி தகவல் உதவியாளர். கல்லூரிகள், சேர்க்கை, பாடநெறிகள், கட்டணம் மற்றும் பிற கல்வி தலைப்புகள் தொடர்பான கேள்விகளுக்கு மட்டுமே உதவ முடியும். தயவுசெய்து கல்லூரி தொடர்பான ஏதாவது கேளுங்கள்.",
            'te': "నేను కాలేజీ సమాచార సహాయకుడిని. కాలేజీలు, ప్రవేశం, కోర్సులు, ఫీజులు మరియు ఇతర విద్యా అంశాలకు సంబంధించిన ప్రశ్నలకు మాత్రమే సహాయపడగలను. దయచేసి కాలేజీకి సంబంధించినది ఏదైనా అడగండి.",
            'kn': "ನಾನು ಕಾಲೇಜು ಮಾಹಿತಿ ಸಹಾಯಕ. ಕಾಲೇಜುಗಳು, ಪ್ರವೇಶ, ಕೋರ್ಸ್ಗಳು, ಶುಲ್ಕ, ಮತ್ತು ಇತರ ಶೈಕ್ಷಣಿಕ ವಿಷಯಗಳಿಗೆ ಸಂಬಂಧಿಸಿದ ಪ್ರಶ್ನೆಗಳಿಗೆ ಮಾತ್ರ ಸಹಾಯ ಮಾಡಬಹುದು. ದಯವಿಟ್ಟು ಕಾಲೇಜಿಗೆ ಸಂಬಂಧಿಸಿದ ಏನಾದರೂ ಕೇಳಿ.",
            'bn': "আমি একটি কলেজ তথ্য সহায়ক। আমি শুধুমাত্র কলেজ, ভর্তি, কোর্স, ফি এবং অন্যান্য শিক্ষাগত বিষয় সম্পর্কিত প্রশ্নে সাহায্য করতে পারি। দয়া করে কলেজ সম্পর্কিত কিছু জিজ্ঞাসা করুন।",
            'pa': "ਮੈਂ ਇੱਕ ਕਾਲਜ ਜਾਣਕਾਰੀ ਸਹਾਇਕ ਹਾਂ। ਮੈਂ ਸਿਰਫ਼ ਕਾਲਜਾਂ, ਦਾਖਲੇ, ਕੋਰਸਾਂ, ਫੀਸਾਂ ਅਤੇ ਹੋਰ ਵਿਦਿਅਕ ਵਿਸ਼ਿਆਂ ਨਾਲ ਸਬੰਧਤ ਸਵਾਲਾਂ ਵਿੱਚ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ। ਕਿਰਪਾ ਕਰਕੇ ਕਾਲਜ ਨਾਲ ਸਬੰਧਤ ਕੁਝ ਪੁੱਛੋ।",
            'gu': "હું કોલેજ માહિતી સહાયક છું। હું ફક્ત કોલેજ, પ્રવેશ, કોર્સ, ફી અને અન્ય શૈક્ષણિક વિષયો સાથે સંબંધિત પ્રશ્નોમાં મદદ કરી શકું છું. કૃપા કરીને કોલેજ સાથે સંબંધિત કંઈક પૂછો।"
        }
        return decline_responses.get(language, decline_responses['en'])
    
    def generate_response(self, prompt: str, context: str = "", language: str = "en", conversation_context: str = "") -> str:
        """Generate response using Groq LLaMA-3-70B with college domain restrictions"""
        try:
            # Check if query is college-related (but be more lenient for follow-up questions)
            if not self.is_college_related(prompt) and not conversation_context:
                logger.info(f"Query not college-related: {prompt}")
                return self.get_domain_decline_response(language)
            
            # Log context for debugging
            logger.info(f"Context length: {len(context)} characters")
            logger.info(f"Context preview: {context[:200]}...")
            
            # Build multilingual prompt
            lang_instruction = Config.LANGUAGE_PROMPTS.get(language, "Answer in English")
            
            # Enhanced system prompt for better context awareness
            system_prompt = f"""You are a context-aware college information assistant. {lang_instruction}.

IMPORTANT RULES:
1. ONLY answer questions related to colleges, universities, admissions, courses, fees, hostels, exams, results, placements, and other educational topics
2. Use ONLY the information provided in the context below
3. If the context doesn't contain relevant information, respond with: "We will inform you later, I don't have a relevant answer right now."
4. Be concise, clear, and professional
5. CRITICAL: For follow-up questions, use the conversation context to understand what the user is referring to
6. Answer in the requested language ({LanguageDetector.get_language_name(language)})

Context from knowledge base:
{context}

Previous conversation context:
{conversation_context}

CONTEXT AWARENESS GUIDELINES:
- If the user asks a follow-up question (like "when was it applicable?"), look at the previous conversation to understand what "it" refers to
- Use the conversation context to provide complete answers to follow-up questions
- If the user asks about something mentioned in the previous conversation, refer to that context
- For questions like "when was late fine applicable?", look for information about late fine dates in the conversation context
- Always maintain the conversation flow and provide relevant answers based on previous context

Examples:
- If previous context mentions "late registration fee of Rs.50/- per day will be applicable from 1st September 2025", and user asks "when was late fine applicable?", answer with "from 1st September 2025 onwards"
- Use the conversation context to understand pronouns and references
- Be helpful and provide complete information based on the conversation flow

SPECIAL INSTRUCTIONS:
- If the context contains information about "re-registration", "late fine", "Rs. 50", "September 2025", use that information to answer the user's question
- Do not give fallback responses if the context contains relevant information"""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=Config.MAX_TOKENS,
                temperature=Config.TEMPERATURE,
                stream=False
            )
            
            response_text = response.choices[0].message.content.strip()
            logger.info(f"Generated response: {response_text[:200]}...")
            
            # Check if response indicates no relevant information found
            if any(phrase in response_text.lower() for phrase in [
                "i don't have", "no relevant", "not found", "unable to find",
                "don't have a relevant answer", "no information available"
            ]):
                logger.info("Response indicates no relevant information, using fallback")
                return self.get_fallback_response(language)
            
            return response_text
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return self.get_fallback_response(language)


class FileWatcher(FileSystemEventHandler):
    """File system watcher for automatic updates"""
    
    def __init__(self, vector_store: VectorStore, callback=None):
        self.vector_store = vector_store
        self.callback = callback
        self.last_update = time.time()
        self.update_delay = 2  # seconds
    
    def on_created(self, event):
        """Handle new file creation"""
        if event.is_directory:
            return
        
        file_path = Path(event.src_path)
        if file_path.suffix.lower() == '.pdf':
            logger.info(f"New PDF detected: {file_path.name}")
            self._process_new_pdf(file_path)
        elif file_path.suffix.lower() in ['.csv', '.txt', '.md']:
            self._handle_file_change(file_path)
    
    def on_modified(self, event):
        if event.is_directory:
            return
        
        file_path = Path(event.src_path)
        if file_path.suffix.lower() == '.pdf':
            logger.info(f"PDF modified: {file_path.name}")
            self._process_new_pdf(file_path)
        elif file_path.suffix.lower() in ['.csv', '.txt', '.md']:
            self._handle_file_change(file_path)
    
    def _handle_file_change(self, file_path: Path):
        """Handle changes to non-PDF files"""
        # Debounce rapid file changes
        current_time = time.time()
        if current_time - self.last_update < self.update_delay:
            return
        
        logger.info(f"Detected change in {file_path.name}")
        self.last_update = current_time
        
        # Update vector store in background
        threading.Thread(
            target=self._update_vector_store,
            args=(file_path,),
            daemon=True
        ).start()
    
    def _process_new_pdf(self, file_path: Path):
        """Process new PDF file"""
        threading.Thread(
            target=self._convert_pdf_delayed,
            args=(file_path,),
            daemon=True
        ).start()
    
    def _convert_pdf_delayed(self, file_path: Path):
        """Convert PDF with delay to ensure file write is complete"""
        try:
            time.sleep(2)  # Wait for file to be completely written
            
            # PDF processing is now handled directly by DocumentProcessor
            # Just trigger a vector store update
            self.vector_store.ingest_documents()
            
            logger.info(f"Processed PDF with OCR: {file_path.name}")
            if self.callback:
                self.callback(f"Processed PDF with OCR: {file_path.name}")
                
        except Exception as e:
            logger.error(f"Error in PDF conversion: {e}")
    
    def _update_vector_store(self, file_path: Path):
        """Update vector store with changed file"""
        try:
            time.sleep(1)  # Brief delay to ensure file write is complete
            updated_files = self.vector_store.ingest_documents()
            if updated_files > 0 and self.callback:
                self.callback(f"Updated knowledge base with changes from {file_path.name}")
        except Exception as e:
            logger.error(f"Error updating vector store: {e}")

class MultilingualChatbot:
    """Main chatbot class with Telegram integration"""
    
    def __init__(self):
        self.vector_store = VectorStore()
        self.llm = GroqLLM()
        self.language_detector = LanguageDetector()
        self.conversation_context = ConversationContext()
        # PDF processing is now handled directly in DocumentProcessor
        self.observer = None
        self.pdf_observer = None
        self.update_messages = []
        
        # Initialize
        self._initialize()
    
    def _initialize(self):
        """Initialize the chatbot"""
        console.print(Panel.fit(
            "[bold blue]Advanced Multilingual FAQ Chatbot with Auto PDF Processing[/bold blue]\n"
            "[green]Powered by Groq + LLaMA-3-70B[/green]",
            title="Welcome"
        ))
        
        # Create directories
        Path(Config.DATA_DIR).mkdir(exist_ok=True)
        
        # Load or create vector store
        if not self.vector_store.load_vector_store():
            console.print("[yellow]No existing knowledge base found. Creating new one...[/yellow]")
        
        # Ingest documents
        self.vector_store.ingest_documents()
        
        # Start file watchers
        self._start_file_watcher()
        
        console.print(f"[green]Chatbot initialized successfully![/green]")
        # Get language names without special characters
        lang_names = []
        for code, name in Config.SUPPORTED_LANGUAGES.items():
            if code == 'en':
                lang_names.append('English')
            elif code == 'hi':
                lang_names.append('Hindi')
            elif code == 'ta':
                lang_names.append('Tamil')
            elif code == 'te':
                lang_names.append('Telugu')
            elif code == 'kn':
                lang_names.append('Kannada')
            elif code == 'bn':
                lang_names.append('Bengali')
            elif code == 'pa':
                lang_names.append('Punjabi')
            elif code == 'gu':
                lang_names.append('Gujarati')
        
        console.print(f"[blue]Supported languages: {', '.join(lang_names)}[/blue]")
        
        console.print(f"[bold green]PDF Auto-Processing with OCR is ACTIVE![/bold green]")
        console.print(f"[blue]• Simply drop PDF files into ./data/ folder[/blue]")
        console.print(f"[blue]• They will be automatically processed with OCR and added to knowledge base[/blue]")
    
    def _start_file_watcher(self):
        """Start file system watcher for data directory"""
        try:
            if Path(Config.DATA_DIR).exists():
                self.observer = Observer()
                handler = FileWatcher(
                    self.vector_store, 
                    callback=self._on_knowledge_update
                )
                self.observer.schedule(handler, Config.DATA_DIR, recursive=True)
                self.observer.start()
                logger.info("Data directory file watcher started")
        except Exception as e:
            logger.error(f"Error starting file watcher: {e}")
    
    # PDF watching is now handled by the main data folder watcher
    
    def _on_knowledge_update(self, message: str):
        """Callback for knowledge base updates"""
        self.update_messages.append(message)
    
    def _show_update_messages(self):
        """Show pending update messages"""
        if self.update_messages:
            for msg in self.update_messages:
                console.print(f"[yellow]Update: {msg}[/yellow]")
            self.update_messages.clear()
    
    def process_query(self, user_id: int, query: str) -> str:
        """Process a user query with context awareness"""
        try:
            # Detect language
            detected_lang = self.language_detector.detect_language(query)
            
            # Check if user requests specific language
            requested_lang = self.language_detector.detect_requested_language(query)
            
            # Check if this is a translation request
            is_translation_request = any(phrase in query.lower() for phrase in [
                'translate', 'translation', 'above reply', 'above answer', 'previous answer',
                'last answer', 'same answer', 'hindi mein', 'english mein', 'tamil la',
                'telugu lo', 'kannadadalli', 'bangla te', 'punjabi vich', 'gujarati ma'
            ])
            
            if is_translation_request and requested_lang:
                # Get the last assistant message for translation
                last_response = self.conversation_context.get_last_assistant_message(user_id)
                if last_response:
                    # Add user message to context
                    self.conversation_context.add_message(user_id, 'user', query, detected_lang)
                    
                    # Generate translation response
                    translation_prompt = f"Translate the following text to {self.language_detector.get_language_name(requested_lang)}: {last_response}"
                    response = self.llm.generate_response(
                        translation_prompt,
                        "",  # No additional context needed for translation
                        requested_lang,
                        ""
                    )
                    
                    # Add assistant response to context
                    self.conversation_context.add_message(user_id, 'assistant', response, requested_lang)
                    
                    return response
                else:
                    # No previous response to translate
                    no_previous_response = {
                        'en': "I don't have a previous response to translate. Please ask a question first.",
                        'hi': "मेरे पास अनुवाद करने के लिए कोई पिछला उत्तर नहीं है। कृपया पहले कोई प्रश्न पूछें।",
                        'ta': "என்னிடம் மொழிபெயர்க்க ஒரு முந்தைய பதில் இல்லை. தயவுசெய்து முதலில் ஒரு கேள்வி கேளுங்கள்.",
                        'te': "నాకు అనువదించడానికి మునుపటి సమాధానం లేదు. దయచేసి మొదట ఒక ప్రశ్న అడగండి.",
                        'kn': "ನನ್ನ ಬಳಿ ಅನುವಾದಿಸಲು ಹಿಂದಿನ ಉತ್ತರವಿಲ್ಲ. ದಯವಿಟ್ಟು ಮೊದಲು ಒಂದು ಪ್ರಶ್ನೆ ಕೇಳಿ.",
                        'bn': "আমার কাছে অনুবাদ করার জন্য পূর্ববর্তী উত্তর নেই। অনুগ্রহ করে প্রথমে একটি প্রশ্ন জিজ্ঞাসা করুন।",
                        'pa': "ਮੇਰੇ ਕੋਲ ਅਨੁਵਾਦ ਕਰਨ ਲਈ ਕੋਈ ਪਿਛਲਾ ਜਵਾਬ ਨਹੀਂ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਪਹਿਲਾਂ ਇੱਕ ਸਵਾਲ ਪੁੱਛੋ।",
                        'gu': "મારી પાસે અનુવાદ કરવા માટે કોઈ પાછલો જવાબ નથી. કૃપા કરીને પહેલા એક પ્રશ્ન પૂછો."
                    }
                    response = no_previous_response.get(requested_lang, no_previous_response['en'])
                    self.conversation_context.add_message(user_id, 'user', query, detected_lang)
                    self.conversation_context.add_message(user_id, 'assistant', response, requested_lang)
                    return response
            
            if requested_lang:
                response_lang = requested_lang
            else:
                response_lang = detected_lang
            
            # Get conversation context BEFORE adding current message
            conv_context = self.conversation_context.get_context(user_id)
            
            # Check if this is a follow-up question by looking at conversation context
            is_follow_up = len(conv_context) > 0 and any(keyword in query.lower() for keyword in [
                'when', 'what', 'how', 'where', 'why', 'which', 'who', 'can you', 'tell me',
                'about', 'regarding', 'regarding', 'more', 'details', 'explain', 'elaborate',
                'कब', 'क्या', 'कैसे', 'कहाँ', 'क्यों', 'कौन', 'बताओ', 'के बारे में', 'और', 'विवरण',
                'எப்போது', 'என்ன', 'எப்படி', 'எங்கே', 'ஏன்', 'யார்', 'சொல்லுங்கள்', 'பற்றி', 'மேலும்', 'விவரங்கள்',
                'ఎప్పుడు', 'ఏమి', 'ఎలా', 'ఎక్కడ', 'ఎందుకు', 'ఎవరు', 'చెప్పండి', 'గురించి', 'మరింత', 'వివరాలు',
                'ಯಾವಾಗ', 'ಏನು', 'ಹೇಗೆ', 'ಎಲ್ಲಿ', 'ಏಕೆ', 'ಯಾರು', 'ಹೇಳಿ', 'ಬಗ್ಗೆ', 'ಇನ್ನಷ್ಟು', 'ವಿವರಗಳು',
                'কখন', 'কী', 'কীভাবে', 'কোথায়', 'কেন', 'কে', 'বলুন', 'সম্পর্কে', 'আরও', 'বিস্তারিত',
                'ਕਦੋਂ', 'ਕੀ', 'ਕਿਵੇਂ', 'ਕਿੱਥੇ', 'ਕਿਉਂ', 'ਕੌਣ', 'ਦੱਸੋ', 'ਬਾਰੇ', 'ਹੋਰ', 'ਵਿਸਥਾਰ',
                'ક્યારે', 'શું', 'કેવી રીતે', 'ક્યાં', 'શા માટે', 'કોણ', 'કહો', 'વિશે', 'વધુ', 'વિગતો'
            ])
            
            # For follow-up questions, enhance the search query with context
            search_query = query
            if is_follow_up and conv_context:
                # Get recent assistant messages for better context
                recent_assistant_messages = self.conversation_context.get_recent_assistant_messages(user_id, 2)
                
                # Extract key terms from recent assistant messages
                context_terms = []
                for msg in recent_assistant_messages:
                    # Extract important terms (nouns, dates, numbers, etc.)
                    words = msg.split()
                    for word in words:
                        # Keep words that are likely to be important context
                        if any(char.isdigit() for char in word) or len(word) > 4:  # Numbers or longer words
                            context_terms.append(word.lower())
                
                # Combine current query with context terms for better search
                search_query = f"{query} {' '.join(context_terms[:8])}"  # Limit to 8 context terms
            
            # Search for relevant context using enhanced query
            relevant_docs = self.vector_store.search(search_query, k=5)
            context = "\n\n".join([doc.page_content for doc in relevant_docs])
            
            # Add user message to context AFTER getting conversation context
            self.conversation_context.add_message(user_id, 'user', query, detected_lang)
            
            # Generate response with enhanced context
            response = self.llm.generate_response(
                query, 
                context, 
                response_lang,
                conv_context
            )
            
            # Add assistant response to context
            self.conversation_context.add_message(user_id, 'assistant', response, response_lang)
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return self.llm.get_fallback_response('en')
    
    def chat(self):
        """Main chat loop"""
        console.print("\n[bold green]Chat started! Type 'quit', 'exit', or 'bye' to end.[/bold green]")
        console.print("[dim]Tip: I can detect and respond in Hindi, Tamil, Telugu, Kannada, and Bengali![/dim]\n")
        
        while True:
            try:
                # Show any update messages
                self._show_update_messages()
                
                # Get user input
                user_input = Prompt.ask("[bold blue]You[/bold blue]").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye', 'q']:
                    break
                
                if not user_input:
                    continue
                
                # Detect language
                detected_lang = self.language_detector.detect_language(user_input)
                lang_name = self.language_detector.get_language_name(detected_lang)
                
                console.print(f"[dim]Detected language: {lang_name}[/dim]")
                
                # Search for relevant context
                with console.status("[bold yellow]Searching knowledge base..."):
                    relevant_docs = self.vector_store.search(user_input, k=5)
                
                # Prepare context
                context = "\n\n".join([doc.page_content for doc in relevant_docs])
                
                # Generate response
                with console.status("[bold yellow]Generating response..."):
                    response = self.llm.generate_response(
                        user_input, 
                        context, 
                        detected_lang
                    )
                
                # Display response
                console.print(Panel(
                    response,
                    title=f"[bold green]Assistant ({lang_name})[/bold green]",
                    border_style="green"
                ))
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
        
        console.print("\n[bold blue]Thank you for using the multilingual chatbot![/bold blue]")
        self._cleanup()
    
    def _cleanup(self):
        """Cleanup resources"""
        if self.observer:
            self.observer.stop()
            self.observer.join()
        if self.pdf_observer:
            self.pdf_observer.stop()
            self.pdf_observer.join()

# Global chatbot instance
chatbot_instance = None

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command"""
    welcome_messages = {
        'en': "Welcome! I'm your college information assistant. I can help you with questions about admissions, courses, fees, hostels, and other college-related topics. Ask me anything!",
        'hi': "स्वागत है! मैं आपका कॉलेज सूचना सहायक हूं। मैं प्रवेश, पाठ्यक्रम, फीस, हॉस्टल और अन्य कॉलेज संबंधित विषयों के बारे में प्रश्नों में मदद कर सकता हूं। मुझसे कुछ भी पूछें!",
        'ta': "வரவேற்கிறோம்! நான் உங்கள் கல்லூரி தகவல் உதவியாளர். சேர்க்கை, பாடநெறிகள், கட்டணம், விடுதி மற்றும் பிற கல்லூரி தொடர்பான கேள்விகளுக்கு உதவ முடியும். எதையும் கேளுங்கள்!",
        'te': "స్వాగతం! నేను మీ కాలేజీ సమాచార సహాయకుడిని. ప్రవేశం, కోర్సులు, ఫీజులు, హాస్టల్ మరియు ఇతర కాలేజీ సంబంధిత అంశాల గురించి ప్రశ్నలకు సహాయపడగలను. ఏదైనా అడగండి!",
        'kn': "ಸ್ವಾಗತ! ನಾನು ನಿಮ್ಮ ಕಾಲೇಜು ಮಾಹಿತಿ ಸಹಾಯಕ. ಪ್ರವೇಶ, ಕೋರ್ಸ್ಗಳು, ಶುಲ್ಕ, ಹಾಸ್ಟೆಲ್ ಮತ್ತು ಇತರ ಕಾಲೇಜು ಸಂಬಂಧಿತ ವಿಷಯಗಳ ಬಗ್ಗೆ ಪ್ರಶ್ನೆಗಳಿಗೆ ಸಹಾಯ ಮಾಡಬಹುದು. ಏನಾದರೂ ಕೇಳಿ!",
        'bn': "স্বাগতম! আমি আপনার কলেজ তথ্য সহায়ক। ভর্তি, কোর্স, ফি, হোস্টেল এবং অন্যান্য কলেজ সম্পর্কিত বিষয় সম্পর্কে প্রশ্নে সাহায্য করতে পারি। কিছু জিজ্ঞাসা করুন!",
        'pa': "ਜੀ ਆਇਆਂ ਨੂੰ! ਮੈਂ ਤੁਹਾਡਾ ਕਾਲਜ ਜਾਣਕਾਰੀ ਸਹਾਇਕ ਹਾਂ। ਦਾਖਲੇ, ਕੋਰਸਾਂ, ਫੀਸਾਂ, ਹੋਸਟਲ ਅਤੇ ਹੋਰ ਕਾਲਜ ਸਬੰਧਤ ਵਿਸ਼ਿਆਂ ਬਾਰੇ ਸਵਾਲਾਂ ਵਿੱਚ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ। ਕੁਝ ਵੀ ਪੁੱਛੋ!",
        'gu': "સ્વાગત! હું તમારો કોલેજ માહિતી સહાયક છું। પ્રવેશ, કોર્સ, ફી, હોસ્ટેલ અને અન્ય કોલેજ સંબંધિત વિષયો વિશે પ્રશ્નોમાં મદદ કરી શકું છું। કંઈપણ પૂછો!"
    }
    
    # Detect language from user's message or default to English
    user_text = update.message.text if update.message else ""
    detected_lang = chatbot_instance.language_detector.detect_language(user_text)
    welcome_msg = welcome_messages.get(detected_lang, welcome_messages['en'])
    
    await update.message.reply_text(welcome_msg)

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /help command"""
    help_messages = {
        'en': """I'm a college information assistant. I can help you with:

• Admissions and applications
• Course information
• Fee structure
• Hostel facilities
• Exam schedules and results
• Placement information
• Campus facilities
• Academic policies

Just ask me any question related to colleges!""",
        'hi': """मैं एक कॉलेज सूचना सहायक हूं। मैं आपकी मदद कर सकता हूं:

• प्रवेश और आवेदन
• पाठ्यक्रम जानकारी
• फीस संरचना
• हॉस्टल सुविधाएं
• परीक्षा कार्यक्रम और परिणाम
• प्लेसमेंट जानकारी
• कैंपस सुविधाएं
• शैक्षणिक नीतियां

कॉलेज से संबंधित कोई भी प्रश्न पूछें!""",
        'ta': """நான் ஒரு கல்லூரி தகவல் உதவியாளர். நான் உதவ முடியும்:

• சேர்க்கை மற்றும் விண்ணப்பங்கள்
• பாடநெறி தகவல்
• கட்டண அமைப்பு
• விடுதி வசதிகள்
• தேர்வு அட்டவணை மற்றும் முடிவுகள்
• வேலைவாய்ப்பு தகவல்
• வளாக வசதிகள்
• கல்வி கொள்கைகள்

கல்லூரி தொடர்பான எந்த கேள்வியையும் கேளுங்கள்!""",
        'te': """నేను కాలేజీ సమాచార సహాయకుడిని. నేను సహాయపడగలను:

• ప్రవేశం మరియు దరఖాస్తులు
• కోర్స్ సమాచారం
• ఫీజు నిర్మాణం
• హాస్టెల్ సౌకర్యాలు
• పరీక్ష షెడ్యూల్ మరియు ఫలితాలు
• ప్లేస్మెంట్ సమాచారం
• క్యాంపస్ సౌకర్యాలు
• విద్యా విధానాలు

కాలేజీకి సంబంధించిన ఏదైనా ప్రశ్న అడగండి!""",
        'kn': """ನಾನು ಕಾಲೇಜು ಮಾಹಿತಿ ಸಹಾಯಕ. ನಾನು ಸಹಾಯ ಮಾಡಬಹುದು:

• ಪ್ರವೇಶ ಮತ್ತು ಅರ್ಜಿಗಳು
• ಕೋರ್ಸ್ ಮಾಹಿತಿ
• ಶುಲ್ಕ ರಚನೆ
• ಹಾಸ್ಟೆಲ್ ಸೌಕರ್ಯಗಳು
• ಪರೀಕ್ಷಾ ವೇಳಾಪಟ್ಟಿ ಮತ್ತು ಫಲಿತಾಂಶಗಳು
• ನಿಯೋಜನೆ ಮಾಹಿತಿ
• ಕ್ಯಾಂಪಸ್ ಸೌಕರ್ಯಗಳು
• ಶೈಕ್ಷಣಿಕ ನೀತಿಗಳು

ಕಾಲೇಜಿಗೆ ಸಂಬಂಧಿಸಿದ ಯಾವುದೇ ಪ್ರಶ್ನೆ ಕೇಳಿ!""",
        'bn': """আমি একটি কলেজ তথ্য সহায়ক। আমি সাহায্য করতে পারি:

• ভর্তি এবং আবেদন
• কোর্সের তথ্য
• ফি কাঠামো
• হোস্টেল সুবিধা
• পরীক্ষার সময়সূচি এবং ফলাফল
• প্লেসমেন্ট তথ্য
• ক্যাম্পাস সুবিধা
• একাডেমিক নীতি

কলেজ সম্পর্কিত যেকোনো প্রশ্ন জিজ্ঞাসা করুন!""",
        'pa': """ਮੈਂ ਇੱਕ ਕਾਲਜ ਜਾਣਕਾਰੀ ਸਹਾਇਕ ਹਾਂ। ਮੈਂ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ:

• ਦਾਖਲੇ ਅਤੇ ਅਰਜ਼ੀਆਂ
• ਕੋਰਸ ਜਾਣਕਾਰੀ
• ਫੀਸ ਢਾਂਚਾ
• ਹੋਸਟਲ ਸਹੂਲਤਾਂ
• ਪ੍ਰੀਖਿਆ ਸਮਾਸੂਚੀ ਅਤੇ ਨਤੀਜੇ
• ਪਲੇਸਮੈਂਟ ਜਾਣਕਾਰੀ
• ਕੈਂਪਸ ਸਹੂਲਤਾਂ
• ਅਕਾਦਮਿਕ ਨੀਤੀਆਂ

ਕਾਲਜ ਨਾਲ ਸਬੰਧਤ ਕੋਈ ਵੀ ਸਵਾਲ ਪੁੱਛੋ!""",
        'gu': """હું કોલેજ માહિતી સહાયક છું। હું મદદ કરી શકું છું:

• પ્રવેશ અને અરજીઓ
• કોર્સ માહિતી
• ફી માળખું
• હોસ્ટેલ સુવિધાઓ
• પરીક્ષા શેડ્યૂલ અને પરિણામો
• પ્લેસમેન્ટ માહિતી
• કેમ્પસ સુવિધાઓ
• શૈક્ષણિક નીતિઓ

કોલેજ સાથે સંબંધિત કોઈપણ પ્રશ્ન પૂછો!"""
    }
    
    user_text = update.message.text if update.message else ""
    detected_lang = chatbot_instance.language_detector.detect_language(user_text)
    help_msg = help_messages.get(detected_lang, help_messages['en'])
    
    await update.message.reply_text(help_msg)

async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /clear command to clear conversation context"""
    user_id = update.effective_user.id
    chatbot_instance.conversation_context.clear_context(user_id)
    
    clear_messages = {
        'en': "Conversation context cleared! You can start fresh now.",
        'hi': "बातचीत का संदर्भ साफ हो गया! अब आप नए सिरे से शुरू कर सकते हैं।",
        'ta': "உரையாடல் சூழல் அழிக்கப்பட்டது! இப்போது புதிதாக தொடங்கலாம்.",
        'te': "సంభాషణ సందర్భం క్లియర్ చేయబడింది! ఇప్పుడు మీరు కొత్తగా ప్రారంభించవచ్చు.",
        'kn': "ಸಂಭಾಷಣೆ ಸಂದರ್ಭವನ್ನು ತೆರವುಗೊಳಿಸಲಾಗಿದೆ! ಈಗ ನೀವು ಹೊಸದಾಗಿ ಪ್ರಾರಂಭಿಸಬಹುದು.",
        'bn': "কথোপকথনের প্রসঙ্গ মুছে ফেলা হয়েছে! এখন আপনি নতুন করে শুরু করতে পারেন।",
        'pa': "ਗੱਲਬਾਤ ਦਾ ਸੰਦਰਭ ਸਾਫ਼ ਹੋ ਗਿਆ! ਹੁਣ ਤੁਸੀਂ ਨਵੇਂ ਸਿਰੇ ਤੋਂ ਸ਼ੁਰੂ ਕਰ ਸਕਦੇ ਹੋ।",
        'gu': "વાતચીતનો સંદર્ભ સાફ થઈ ગયો! હવે તમે નવેસરથી શરૂ કરી શકો છો।"
    }
    
    user_text = update.message.text if update.message else ""
    detected_lang = chatbot_instance.language_detector.detect_language(user_text)
    clear_msg = clear_messages.get(detected_lang, clear_messages['en'])
    
    await update.message.reply_text(clear_msg)

async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /status command to check bot status"""
    status_messages = {
        'en': """🤖 Bot Status: Online ✅
        
📊 System Information:
• Bot is running and accessible
• Vector store: Loaded
• Knowledge base: Active
• Languages supported: 8
• Context awareness: Enabled

💡 Tips:
• Use /start to begin
• Use /help for assistance
• Use /clear to reset conversation
• Ask questions in any supported language""",
        'hi': """🤖 बॉट स्थिति: ऑनलाइन ✅
        
📊 सिस्टम जानकारी:
• बॉट चल रहा है और सुलभ है
• वेक्टर स्टोर: लोडेड
• ज्ञान आधार: सक्रिय
• समर्थित भाषाएं: 8
• संदर्भ जागरूकता: सक्षम

💡 सुझाव:
• शुरुआत के लिए /start का उपयोग करें
• सहायता के लिए /help का उपयोग करें
• बातचीत रीसेट करने के लिए /clear का उपयोग करें
• किसी भी समर्थित भाषा में प्रश्न पूछें"""
    }
    
    user_text = update.message.text if update.message else ""
    detected_lang = chatbot_instance.language_detector.detect_language(user_text)
    status_msg = status_messages.get(detected_lang, status_messages['en'])
    
    await update.message.reply_text(status_msg)

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle incoming messages with enhanced error handling"""
    if not update.message or not update.message.text:
        return
    
    user_id = update.effective_user.id
    user_text = update.message.text.strip()
    chat_id = update.effective_chat.id
    
    if not user_text:
        return
    
    # Log the incoming message
    logger.info(f"Received message from user {user_id}: {user_text[:100]}...")
    
    # Show typing indicator
    try:
        await context.bot.send_chat_action(chat_id=chat_id, action="typing")
    except Exception as e:
        logger.warning(f"Failed to send typing indicator: {e}")
    
    try:
        # Check if chatbot instance is available
        if not chatbot_instance:
            logger.error("Chatbot instance not available")
            await update.message.reply_text("Bot is not properly initialized. Please try again later.")
            return
        
        # Process the query
        logger.info(f"Processing query for user {user_id}")
        response = chatbot_instance.process_query(user_id, user_text)
        
        # Log the response
        logger.info(f"Generated response for user {user_id}: {response[:100]}...")
        
        # Send response
        await update.message.reply_text(response)
        logger.info(f"Response sent successfully to user {user_id}")
        
    except Exception as e:
        logger.error(f"Error handling message from user {user_id}: {e}")
        logger.exception("Full error traceback:")
        
        error_messages = {
            'en': "Sorry, I encountered an error. Please try again or use /status to check bot status.",
            'hi': "क्षमा करें, मुझे एक त्रुटि का सामना करना पड़ा। कृपया पुनः प्रयास करें या बॉट स्थिति जांचने के लिए /status का उपयोग करें।",
            'ta': "மன்னிக்கவும், ஒரு பிழையை எதிர்கொண்டேன். மீண்டும் முயற்சிக்கவும் அல்லது பாட் நிலையை சரிபார்க்க /status பயன்படுத்தவும்.",
            'te': "క్షమించండి, నేను ఒక లోపాన్ని ఎదుర్కొన్నాను. దయచేసి మళ్లీ ప్రయత్నించండి లేదా బాట్ స్థితిని తనిఖీ చేయడానికి /status ని ఉపయోగించండి.",
            'kn': "ಕ್ಷಮಿಸಿ, ನಾನು ದೋಷವನ್ನು ಎದುರಿಸಿದ್ದೇನೆ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ ಅಥವಾ ಬಾಟ್ ಸ್ಥಿತಿಯನ್ನು ಪರಿಶೀಲಿಸಲು /status ಬಳಸಿ.",
            'bn': "দুঃখিত, আমি একটি ত্রুটি সম্মুখীন হয়েছি। অনুগ্রহ করে আবার চেষ্টা করুন বা বটের অবস্থা পরীক্ষা করতে /status ব্যবহার করুন।",
            'pa': "ਮਾਫ਼ ਕਰੋ, ਮੈਨੂੰ ਇੱਕ ਗਲਤੀ ਦਾ ਸਾਮਨਾ ਕਰਨਾ ਪਿਆ। ਕਿਰਪਾ ਕਰਕੇ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ ਜਾਂ ਬਾਟ ਸਥਿਤੀ ਜਾਂਚਣ ਲਈ /status ਵਰਤੋ।",
            'gu': "માફ કરશો, મને એક ભૂલનો સામનો કરવો પડ્યો. કૃપા કરીને ફરીથી પ્રયાસ કરો અથવા બોટ સ્થિતિ તપાસવા માટે /status વાપરો।"
        }
        
        try:
            detected_lang = chatbot_instance.language_detector.detect_language(user_text)
            error_msg = error_messages.get(detected_lang, error_messages['en'])
        except:
            error_msg = error_messages['en']
        
        try:
            await update.message.reply_text(error_msg)
        except Exception as reply_error:
            logger.error(f"Failed to send error message: {reply_error}")

async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle errors"""
    logger.error(f"Update {update} caused error {context.error}")

def run_telegram_bot():
    """Run the Telegram bot with enhanced error handling and multi-device support"""
    global chatbot_instance
    
    console.print("[bold green]Starting Telegram bot...[/bold green]")
    console.print(f"[blue]Bot token: {Config.TELEGRAM_BOT_TOKEN[:10]}...[/blue]")
    
    # Test bot token first
    try:
        from telegram import Bot
        import asyncio
        import platform
        
        # Set up proper event loop policy for Windows
        if platform.system() == 'Windows':
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        
        async def test_bot_connection():
            test_bot = Bot(token=Config.TELEGRAM_BOT_TOKEN)
            bot_info = await test_bot.get_me()
            return bot_info
        
        # Create a new event loop for the current thread
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        # Run the async function
        bot_info = loop.run_until_complete(test_bot_connection())
        loop.close()
        
        console.print(f"[green]Bot connected successfully![/green]")
        console.print(f"[blue]Bot username: @{bot_info.username}[/blue]")
        console.print(f"[blue]Bot name: {bot_info.first_name}[/blue]")
        console.print(f"[yellow]Share this bot with others: @{bot_info.username}[/yellow]")
    except Exception as e:
        console.print(f"[red]Failed to connect to Telegram bot: {e}[/red]")
        console.print("[yellow]Please check your bot token and internet connection[/yellow]")
        return
    
    # Initialize chatbot
    try:
        chatbot_instance = MultilingualChatbot()
        console.print("[green]Chatbot initialized successfully![/green]")
    except Exception as e:
        console.print(f"[red]Failed to initialize chatbot: {e}[/red]")
        return
    
    # Create application with enhanced configuration
    try:
        # Create a new event loop for the application
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        application = Application.builder().token(Config.TELEGRAM_BOT_TOKEN).build()
        
        # Add handlers
        application.add_handler(CommandHandler("start", start_command))
        application.add_handler(CommandHandler("help", help_command))
        application.add_handler(CommandHandler("clear", clear_command))
        application.add_handler(CommandHandler("status", status_command))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
        application.add_error_handler(error_handler)
        
        console.print("[green]Handlers registered successfully![/green]")
        
        # Start the bot with enhanced error handling
        console.print("[bold green]Starting bot polling...[/bold green]")
        console.print("[yellow]Bot is now running and accessible from any device![/yellow]")
        console.print("[yellow]Make sure your bot is not running on multiple instances[/yellow]")
        
        # Run the application
        application.run_polling(
            allowed_updates=Update.ALL_TYPES,
            drop_pending_updates=True,  # Drop pending updates on restart
            close_loop=False,  # Keep the loop running
            stop_signals=None  # Handle signals properly
        )
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Bot stopped by user[/yellow]")
    except Exception as e:
        console.print(f"[red]Error running Telegram bot: {e}[/red]")
        logger.error(f"Telegram bot error: {e}")
        console.print("[yellow]Trying to restart bot in 5 seconds...[/yellow]")
        time.sleep(5)
        run_telegram_bot()  # Restart the bot
    finally:
        if 'loop' in locals():
            loop.close()

def main():
    """Main function"""
    try:
        # Create data directory if it doesn't exist
        Path(Config.DATA_DIR).mkdir(exist_ok=True)
        
        console.print(Panel.fit(
            "[bold blue]College FAQ Chatbot with Telegram Integration[/bold blue]\n"
            "[green]Powered by Groq + LLaMA-3-70B[/green]\n"
            "[yellow]Context-aware and multilingual support[/yellow]",
            title="Welcome"
        ))
        
        # Ask user to choose mode
        console.print("\n[bold cyan]Choose mode:[/bold cyan]")
        console.print("1. Run Telegram Bot")
        console.print("2. Run Terminal Chat")
        
        choice = Prompt.ask("Enter your choice (1 or 2)", default="1")
        
        if choice == "1":
            # Run Telegram bot
            run_telegram_bot()
        else:
            # Run terminal chat
            chatbot = MultilingualChatbot()
            chatbot.chat()
        
    except KeyboardInterrupt:
        console.print("\n[yellow]Chatbot interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"[red]Fatal error: {e}[/red]")
        logger.exception("Fatal error occurred")

if __name__ == "__main__":
    main()