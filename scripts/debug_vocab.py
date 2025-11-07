"""Debug script to show vocabulary size and default decoder output dimension."""

from loguru import logger

from alphanovo.model.alphanovo import AlphaNovo


def main() -> None:
    """Display vocabulary size and default decoder output dimension."""
    # Create an Alphabet instance with default parameters
    alphanovo = AlphaNovo()
    alphabet = alphanovo.alphabet

    # Get vocabulary size
    vocab_size = alphabet.vocab_size

    # Default decoder output dimension (from PeptideDecoder.__init__)
    default_decoder_dim_model = 128

    # Log the information
    logger.info(f"Vocabulary size: {vocab_size}")
    logger.info(f"Default decoder output dimension (dim_model): {default_decoder_dim_model}")


if __name__ == "__main__":
    main()
