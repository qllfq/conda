"""
张量的形状操作
涉及到的API：
    reshape():在不改变数据的前提下，改变张量的形状，reshape(行，列)
    unsqueeze():增加一个维度
    squeeze()：删除为1的维度，降维
    transpose()：交换两个维度
    permute()：交换多个维度
    view()：只能修改连续的张量形状，连续张量=内存中存储顺序和张量中显示顺序相同
    contiguous()：把不连续的张量-->连续的张量。修改内存中的存储顺序即张量中显示的顺序。
    is_contiguous()：判断张量是否连续
"""
import torch

torch.manual_seed(6)
def dm01():
    t = torch.randint(1,10,(2,3))
    print(f't:{t.shape}')
    print(t.is_contiguous())
    t.view(3,2)
    #通过transpose后张量不连续了
    t1 = t.transpose(0,1)
    t1.contiguous().view(3,2)

if __name__ == '__main__':
    dm01()