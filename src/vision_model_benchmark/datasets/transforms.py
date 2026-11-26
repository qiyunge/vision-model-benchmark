from dataclasses import dataclass

from torch.utils.data import Dataset, DataLoader
from torch import Tensor
type ImageSample = tuple[Tensor, int]
@dataclass(frozen=True)
class DatasetSplits:
    train:list[int]
    val:list[int]
    test:list[int]
    
@dataclass(frozen=True)
class DatasetBundle:
    
    