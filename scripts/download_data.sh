#!/bin/bash
# Download and prepare datasets for the Residanat RAG project
# Owner: Rihem (R3)
# Large files (Wikipedia dump, PDFs, models) are kept outside Git

set -e  # Exit on error

echo "📦 Downloading Residanat RAG datasets..."

# Create data directories
mkdir -p data/raw/wikipedia
mkdir -p data/raw/guidelines
mkdir -p data/processed
mkdir -p data/samples
mkdir -p indexes

# Wikipedia French medical dump
# Using WikiProject Medicine categories
echo "⬇️  Downloading Wikipedia FR dump (medical categories)..."
WIKI_DUMP_URL="https://dumps.wikimedia.org/frwiki/latest/frwiki-latest-pages-articles.xml.bz2"
WIKI_FILE="data/raw/wikipedia/frwiki-latest-pages-articles.xml.bz2"

if [ ! -f "$WIKI_FILE" ]; then
    echo "   Downloading from $WIKI_DUMP_URL ..."
    # Use curl or wget depending on availability
    if command -v curl &> /dev/null; then
        curl -L -o "$WIKI_FILE" "$WIKI_DUMP_URL"
    elif command -v wget &> /dev/null; then
        wget -O "$WIKI_FILE" "$WIKI_DUMP_URL"
    else
        echo "❌ Neither curl nor wget found. Please install one of them."
        exit 1
    fi
    echo "   ✅ Downloaded $(du -h "$WIKI_FILE" | cut -f1)"
else
    echo "   ✅ Wikipedia dump already exists"
fi

# Medical guidelines (PDFs)
# These should be downloaded manually or from a shared drive
echo ""
echo "📄 Guidelines PDFs:"
echo "   Please download medical guidelines PDFs to data/raw/guidelines/"
echo "   Required guidelines:"
echo "   - WHO clinical guidelines"
echo "   - KDIGO 2024"
echo "   - ESC cardiology guidelines"
echo "   - ADA diabetes guidelines"
echo ""
echo "   See docs/licences.md for sources and licensing information"

# Create sample data for quick testing
echo ""
echo "📝 Creating sample data..."
cat > data/samples/sample_chunks.jsonl <<'EOF'
{"id":"wiki:Diabète_de_type_2#1","text":"Le diabète de type 2 est une maladie métabolique chronique caractérisée par une hyperglycémie.","source":"wikipedia_fr","doc_title":"Diabète de type 2","lang":"fr","module":"endocrinologie"}
{"id":"wiki:Hypertension_artérielle#1","text":"L'hypertension artérielle (HTA) est définie par une pression artérielle systolique ≥ 140 mmHg et/ou diastolique ≥ 90 mmHg.","source":"wikipedia_fr","doc_title":"Hypertension artérielle","lang":"fr","module":"cardiologie"}
{"id":"wiki:Accident_vasculaire_cérébral#1","text":"Un accident vasculaire cérébral (AVC) survient lorsque la circulation sanguine vers le cerveau est interrompue.","source":"wikipedia_fr","doc_title":"Accident vasculaire cérébral","lang":"fr","module":"neurologie"}
EOF

echo "   ✅ Created sample_chunks.jsonl"

echo ""
echo "✅ Data download complete!"
echo ""
echo "Next steps:"
echo "1. Run scripts/build_wiki_corpus.py to process the Wikipedia dump"
echo "2. Add guideline PDFs to data/raw/guidelines/"
echo "3. See README.md for full setup instructions"
