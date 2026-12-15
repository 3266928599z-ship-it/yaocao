"""A gripper operation owns the command channel until its context has closed."""
from concurrent.futures import Future
import threading


class GripperJob:
    def __init__(self, move):
        self.cancel = threading.Event()
        self.future = Future()

        def run():
            try:
                self.future.set_result(move(lambda: not self.cancel.is_set()))
            except BaseException as exc:
                self.future.set_exception(exc)

        self.thread = threading.Thread(target=run, name="gripper")
        self.thread.start()

    @property
    def done(self):
        return self.future.done()

    def result(self):
        return self.future.result()

    def close(self):
        self.cancel.set()
        self.thread.join()
