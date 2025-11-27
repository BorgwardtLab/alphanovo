import json
import torch
import pytest
from pathlib import Path
from alphanovo.dataset.context_mapper import JsonContextMapper
from alphanovo.dataset.dataset import BaseSpectraDataset

class MockDataset(BaseSpectraDataset):
    def __len__(self):
        return 0
    def __getitem__(self, idx):
        pass

# --- Test JsonContextMapper ---

def test_json_context_mapper(tmp_path):
    # Create a dummy json context file
    data = {
        "file1.h5": [0.1, 0.2, 0.3],
        "file2.h5": [0.4, 0.5, 0.6]
    }
    p = tmp_path / "context.json"
    with open(p, "w") as f:
        json.dump(data, f)
        
    # Test loading
    mapper = JsonContextMapper(p)
    result = mapper.load()
    
    assert "file1.h5" in result
    assert torch.allclose(result["file1.h5"], torch.tensor([0.1, 0.2, 0.3]))
    assert "file2.h5" in result
    assert torch.allclose(result["file2.h5"], torch.tensor([0.4, 0.5, 0.6]))

def test_json_context_mapper_directory(tmp_path):
    # Create two dummy json context files in a directory
    d = tmp_path / "contexts"
    d.mkdir()
    
    data1 = {"file1.h5": [0.1]}
    with open(d / "1.json", "w") as f:
        json.dump(data1, f)
        
    data2 = {"file2.h5": [0.2]}
    with open(d / "2.json", "w") as f:
        json.dump(data2, f)
        
    mapper = JsonContextMapper(d)
    result = mapper.load()
    
    assert len(result) == 2
    assert torch.allclose(result["file1.h5"], torch.tensor([0.1]))
    assert torch.allclose(result["file2.h5"], torch.tensor([0.2]))

def test_json_context_mapper_invalid_path():
    mapper = JsonContextMapper("nonexistent_path")
    with pytest.raises(ValueError, match="No context json files found"):
        mapper.load()

# --- Test Context Matching Strategies (integrated test) ---

def test_context_matching_strategies():
    dataset = MockDataset()
    
    # Setup context map
    ctx1 = torch.tensor([1.0])
    ctx2 = torch.tensor([2.0])
    ctx3 = torch.tensor([3.0])
    
    context_map = {
        "dir/file1": ctx1,          # Key is partial path, no extension
        "file2.json": ctx2,         # Key has different extension
        "/abs/path/file3": ctx3     # Key is absolute path
    }
    
    # Files to match
    files = [
        "/data/file1.hdf",   # Should match dir/file1 by stem 'file1'
        "file2.hdf",         # Should match file2.json by stem 'file2'
        "file3.hdf"          # Should match /abs/path/file3 by stem 'file3'
    ]
    
    dataset._init_contexts(context_map, files)
    
    # Check matches
    # file_idx_to_context_idx maps index in 'files' list to index in 'dataset.contexts'
    
    # We expect all 3 to be matched
    assert len(dataset.contexts) == 3
    
    # Index 0 -> file1 -> ctx1
    idx0 = dataset.file_idx_to_context_idx.get(0)
    assert idx0 is not None
    assert torch.equal(dataset.contexts[idx0], ctx1)

    # Index 1 -> file2 -> ctx2
    idx1 = dataset.file_idx_to_context_idx.get(1)
    assert idx1 is not None
    assert torch.equal(dataset.contexts[idx1], ctx2)

    # Index 2 -> file3 -> ctx3
    idx2 = dataset.file_idx_to_context_idx.get(2)
    assert idx2 is not None
    assert torch.equal(dataset.contexts[idx2], ctx3)


