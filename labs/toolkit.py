"""أدوات ووكيل صغير لدروس الوحدة 22: سجل أدوات يتحقق من المعاملات قبل التنفيذ، وآلة حاسبة آمنة، وحلقة وكيل بحد للخطوات."""
import ast
import inspect
import operator


class Tools:
    """كل دالة مسجلة أداة. اسمها ونص توثيقها وأنواع معاملاتها هي «المخطط» الذي يراه النموذج."""

    def __init__(self):
        self.functions = {}

    def register(self, function):
        self.functions[function.__name__] = function
        return function

    def schema(self):
        return [{"name": name, "description": (f.__doc__ or "").strip().split("\n")[0],
                 "parameters": {p.name: p.annotation.__name__ for p in inspect.signature(f).parameters.values()}}
                for name, f in self.functions.items()]

    def call(self, request):
        """ينفذ طلبًا {"tool": ..., "args": {...}}. الخطأ يعود رسالة يقرؤها النموذج، لا استثناءً يوقف البرنامج."""
        function = self.functions.get(request.get("tool"))
        if function is None:
            return {"ok": False, "error": f"unknown tool {request.get('tool')!r}; available: {sorted(self.functions)}"}
        parameters = inspect.signature(function).parameters
        args = request.get("args", {})
        missing, extra = set(parameters) - set(args), set(args) - set(parameters)
        if missing or extra:
            return {"ok": False, "error": f"missing {sorted(missing)}, unexpected {sorted(extra)}"}
        for name, value in args.items():
            wanted = parameters[name].annotation
            # العدد الصحيح مقبول حيث يُطلب عشري، والعكس مرفوض لأنه يفقد معلومات
            if not (isinstance(value, wanted) or (wanted is float and isinstance(value, int))) or isinstance(value, bool):
                return {"ok": False, "error": f"{name} must be {wanted.__name__}, got {type(value).__name__}"}
        try:
            return {"ok": True, "result": function(**args)}
        except (ValueError, ZeroDivisionError, KeyError) as error:
            return {"ok": False, "error": f"{type(error).__name__}: {error}"}


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.Pow: operator.pow, ast.USub: operator.neg}


def calculate(expression: str) -> float:
    """يحسب تعبيرًا حسابيًا بالأعداد والعمليات الأساسية فقط. لا eval: النموذج قد يكتب أي شيء."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            if isinstance(node.op, ast.Pow) and abs(walk(node.right)) > 100:
                raise ValueError("exponent too large")       # يمنع حسابًا يستهلك الذاكرة كلها
            return OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.operand))
        raise ValueError(f"not allowed: {ast.dump(node)[:40]}")
    return walk(ast.parse(expression, mode="eval").body)


def run_agent(policy, tools, task, max_steps=8):
    """حلقة الوكيل: السياسة ترى المهمة وما حدث حتى الآن، فتطلب أداة أو تعطي الجواب. الحد يمنع الدوران بلا نهاية."""
    trace = []
    while len(trace) < max_steps:
        action = policy(task, trace)
        if "answer" in action:
            return action["answer"], trace
        trace.append((action, tools.call(action)))
    return None, trace
