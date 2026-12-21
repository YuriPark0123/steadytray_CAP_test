"""Two local, unidirectional pipes. All control messages fit in PIPE_BUF."""
import os
import select


class Endpoint:
    def __init__(self, rx, tx):
        self.rx,self.tx = rx,tx

    def send(self, buf):
        if os.write(self.tx,buf)!=len(buf):
            raise RuntimeError('partial write')

    def recv(self, size, timeout=None):
        if timeout is not None and not select.select([self.rx],[],[],timeout)[0]:
            raise TimeoutError('worker startup')
        return os.read(self.rx,size)

    def close(self):
        os.close(self.rx)
        os.close(self.tx)


def pair():
    a,b = os.pipe()
    c,d = os.pipe()
    os.set_blocking(b,False)
    return Endpoint(c,b),Endpoint(a,d)
