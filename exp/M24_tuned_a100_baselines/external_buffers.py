"""Borrow a registered CUDA allocation as a Torch tensor."""


class _CudaBf16Storage:
    def __init__(self, pointer, shape):
        self.__cuda_array_interface__ = {
            "version": 3, "shape": tuple(shape), "strides": None,
            "typestr": "<u2", "data": (pointer, False),
        }


def view_registered_bf16(torch, pointer, shape, device):
    owner = _CudaBf16Storage(pointer, shape)
    tensor = torch.as_tensor(owner, device=device).view(torch.bfloat16)
    if tensor.data_ptr() != pointer:
        raise RuntimeError("registered CUDA allocation was copied instead of borrowed")
    return tensor
