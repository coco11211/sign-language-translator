# Contributing to Sign Language Translator

Thank you for considering contributing to the Sign Language Translator project! This document provides guidelines and instructions for contributing.

## Code of Conduct

Be respectful, inclusive, and professional in all interactions.

## How to Contribute

### Reporting Bugs

1. **Check existing issues** to avoid duplicates
2. **Use the bug report template** when creating a new issue
3. **Provide detailed information**:
   - Operating system and version
   - Python version
   - Steps to reproduce
   - Expected vs actual behavior
   - Error messages and logs
   - Screenshots if applicable

### Suggesting Enhancements

1. **Check existing feature requests**
2. **Describe the enhancement** clearly
3. **Explain the use case** and benefits
4. **Provide examples** if possible

### Pull Requests

1. **Fork the repository**
2. **Create a feature branch**:
   ```bash
   git checkout -b feature/your-feature-name
   ```
3. **Make your changes**
4. **Follow the code style** (see below)
5. **Add tests** for new functionality
6. **Update documentation** as needed
7. **Commit with clear messages**:
   ```bash
   git commit -m "Add feature: description"
   ```
8. **Push to your fork**:
   ```bash
   git push origin feature/your-feature-name
   ```
9. **Create a pull request**

## Development Setup

### Prerequisites

- Python 3.8+
- Git
- Virtual environment

### Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/sign-language-translator.git
cd sign-language-translator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
make install-dev
# Or manually:
pip install -r requirements.txt
pip install -e ".[dev]"
```

### Running Tests

```bash
# Run all tests
make test

# Run specific test file
pytest tests/test_detection.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Code Quality

```bash
# Format code
make format

# Run linters
make lint

# All checks
make dev-test
```

## Code Style

### Python Style Guide

We follow PEP 8 with some modifications:

- **Line length**: 100 characters
- **Imports**: Sorted with isort
- **Formatting**: Black formatter
- **Type hints**: Required for public APIs
- **Docstrings**: Google style

### Example

```python
"""Module docstring."""

from typing import List, Optional
import numpy as np


class MyClass:
    """Class docstring.

    Attributes:
        attribute: Description
    """

    def __init__(self, param: int):
        """Initialize the class.

        Args:
            param: Description of parameter
        """
        self.attribute = param

    def my_method(self, data: np.ndarray) -> List[float]:
        """Method docstring.

        Args:
            data: Input data array

        Returns:
            List of processed values

        Raises:
            ValueError: If data is invalid
        """
        if len(data) == 0:
            raise ValueError("Data cannot be empty")

        return data.tolist()
```

### Docstring Format

```python
def function_name(param1: type1, param2: type2) -> return_type:
    """Short description (one line).

    Longer description if needed. Can span multiple lines.

    Args:
        param1: Description of param1
        param2: Description of param2

    Returns:
        Description of return value

    Raises:
        ExceptionType: When this exception is raised

    Examples:
        >>> function_name(1, 2)
        3
    """
    pass
```

## Project Structure

```
src/
├── config/         # Configuration
├── detection/      # Landmark detection
├── models/         # Deep learning models
├── training/       # Training pipeline
├── inference/      # Real-time inference
├── tts/           # Text-to-speech
└── utils/         # Utilities
```

## Testing Guidelines

### What to Test

- All public APIs
- Edge cases
- Error handling
- Integration between components

### Test Structure

```python
"""Test module docstring."""

import pytest
from src.module import Component


class TestComponent:
    """Tests for Component class."""

    @pytest.fixture
    def component(self):
        """Create a component instance."""
        return Component()

    def test_basic_functionality(self, component):
        """Test basic functionality."""
        result = component.process(input_data)
        assert result == expected

    def test_edge_case(self, component):
        """Test edge case."""
        with pytest.raises(ValueError):
            component.process(invalid_data)
```

## Documentation

### Updating Documentation

- Update README.md for user-facing changes
- Update ARCHITECTURE.md for architectural changes
- Update USAGE.md for new features
- Add docstrings to all new code
- Update type hints

### Writing Documentation

- Clear and concise
- Examples for complex features
- Links to related documentation
- Screenshots for UI changes

## Commit Messages

### Format

```
type(scope): subject

body (optional)

footer (optional)
```

### Types

- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation
- `style`: Formatting
- `refactor`: Code restructuring
- `test`: Adding tests
- `chore`: Maintenance

### Examples

```
feat(detection): add hand tracking smoothing

Implement temporal smoothing for hand landmark detection to reduce jitter.

Closes #123
```

```
fix(training): resolve data augmentation bug

Fix issue where time warping could produce empty sequences.
```

## Adding New Features

### New Sign

1. Update `src/config/settings.py`:
   ```python
   SIGNS = [..., "new_sign"]
   ```
2. Collect data:
   ```bash
   python scripts/collect_data.py --sign new_sign --samples 30
   ```
3. Retrain model:
   ```bash
   python scripts/train_model.py
   ```

### New Model Architecture

1. Create in `src/models/`:
   ```python
   class NewModel:
       def __init__(self, ...):
           pass

       def build(self):
           pass
   ```
2. Add tests in `tests/test_models.py`
3. Update documentation

### New Feature Extractor

1. Implement in `src/detection/feature_extractor.py`
2. Add tests
3. Update training pipeline
4. Retrain models

## Review Process

### What We Look For

- Code quality and style
- Test coverage
- Documentation
- Performance impact
- Breaking changes

### Review Timeline

- Initial review: Within 3 days
- Follow-up: Within 1 week
- Merge: When approved by maintainers

## Release Process

1. Update version in `setup.py`
2. Update CHANGELOG.md
3. Create release branch
4. Run full test suite
5. Create GitHub release
6. Publish to PyPI (if applicable)

## Getting Help

- **Issues**: GitHub Issues for bugs
- **Discussions**: GitHub Discussions for questions
- **Email**: maintainer@example.com
- **Documentation**: Check docs/ folder

## Recognition

Contributors will be recognized in:
- README.md contributors section
- Release notes
- Project website (if applicable)

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Additional Resources

- [GitHub Flow](https://guides.github.com/introduction/flow/)
- [Python Style Guide](https://www.python.org/dev/peps/pep-0008/)
- [Writing Good Commit Messages](https://chris.beams.io/posts/git-commit/)
- [Semantic Versioning](https://semver.org/)

Thank you for contributing! 🎉
