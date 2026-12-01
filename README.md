# Image Caption Generator (CNN + LSTM)

An image captioning model that describes an image in a sentence.
It uses InceptionV3 (CNN) to extract image features and an LSTM to generate the caption word by word.

## Dataset
Flickr8k: 8,091 images with 5 captions each.
Split: 6,000 train, 1,000 validation, 1,091 test images.

## Model
- Encoder: pretrained InceptionV3 (2048-dimensional features)
- Decoder: Embedding + LSTM, merged with image features, then Dense + softmax
- Vocabulary size: 2,970, maximum caption length: 38
- Training: Adam optimizer, early stopping (best epoch: 4)

## Results (test set)
| Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|--------|--------|--------|--------|--------|
| Greedy search | 0.5535 | 0.3702 | 0.2382 | 0.1506 |
| Beam search (width 3) | add after running beam_search.py | | | |

## Project files
- `download_data.py`: downloads Flickr8k
- `extract_features.py`: extracts InceptionV3 features
- `prepare_captions.py`: cleans and tokenizes captions
- `train_model.py`: splits the data and trains the LSTM
- `evaluate_model.py`: BLEU evaluation (greedy search)
- `beam_search.py`: greedy vs beam search comparison
- `app.py`: Streamlit web app

## How to run
pip install -r requirements.txt
python download_data.py
python extract_features.py
python prepare_captions.py
python train_model.py
python evaluate_model.py
python -m streamlit run app.py

## Limitations
The model is trained on only about 8,000 images, so it works best on simple scenes (people, dogs, outdoor activities) and can give generic or wrong captions for complex scenes. A larger dataset (Flickr30k, COCO) or an attention mechanism would improve it.