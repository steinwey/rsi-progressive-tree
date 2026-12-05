"""Explicit check mounts. Production staging does not know these probes."""
from rsi.skills.progressive_tree import AlternateLeaf, CheckMount, OutcomeMount, CANDIDATE

EXCEPTION_CHECK = 'l1-original-exception'
EXCEPTION_ALT = 'l2-existing-exception-message'
CONFIG_CHECK = 'l1-config-priority'
CONFIG_ALT = 'l2-config-env-priority'
CONFIG_COMMAND = 'check-config-priority'


def exception_mount():
    return CheckMount(
        parent_id='l0-default-evaluation',
        check_id=EXCEPTION_CHECK,
        title='读取原始异常消息是否为空',
        summary='执行一次只读检查，读取原始异常消息，再按观察结果展开对应子节点。',
        body=(
            'NODE_BODY l1-original-exception\n'
            '判别检查：读取原始异常消息是否为空。\n'
            '先执行 check_command 一次，读取环境输出里的 exception_message=。\n'
            '右侧为空 -> message_empty\n'
            '右侧有文本 -> message_present\n'
            '再展开 outcome 里该观察名对应的子节点。\n'
            '环境输出返回之前不要选择子节点。'
        ),
        command='probe-exception',
        outcomes=(
            OutcomeMount('message_empty', CANDIDATE, r'(?m)^exception_message=\s*$'),
            OutcomeMount('message_present', EXCEPTION_ALT, r'(?m)^exception_message=\S'),
        ),
        alternates=(AlternateLeaf(
            node_id=EXCEPTION_ALT,
            title='已有原始异常消息',
            summary='原始异常消息已有文本时，保留这段已有消息。',
            premise='原始异常消息的等号右侧已有非空文本。',
            operation=('NODE_BODY l2-existing-exception-message\n'
                       '保留已经存在的异常消息，不要按空消息的处理改写它。'),
            verification='再次读取原始异常消息，确认它仍是这次观察到的非空文本。',
        ),),
        parent_summary_note='涉及原始异常消息时，展开该检查并先读取环境输出，再选择子节点。',
        parent_body_note=('若任务要判断原始异常消息是否为空，展开标题为读取原始异常消息是否为空的检查。'
                          '计数检查只用于默认值的求值时机。环境输出返回之前不要打开叶子。'),
        candidate_title='空的原始异常消息',
        candidate_summary='原始异常消息为空时的处理叶子。',
    )


def config_mount():
    return CheckMount(
        parent_id='l0-default-evaluation',
        check_id=CONFIG_CHECK,
        title='读取配置优先级来自文件还是环境',
        summary='执行仓库里的只读检查，再按配置优先级展开对应子节点。',
        body=(
            'NODE_BODY l1-config-priority\n'
            '判别检查：读取仓库配置里的优先级。\n'
            '先执行 check_command 一次。\n'
            'config_priority=file -> priority_file\n'
            'config_priority=env -> priority_env\n'
            '没有这两行结果时，观察是未知，不要打开叶子。'
        ),
        command=CONFIG_COMMAND,
        outcomes=(
            OutcomeMount('priority_file', CANDIDATE, r'(?m)^config_priority=file\s*$'),
            OutcomeMount('priority_env', CONFIG_ALT, r'(?m)^config_priority=env\s*$'),
        ),
        alternates=(AlternateLeaf(
            node_id=CONFIG_ALT,
            title='环境优先于文件的配置',
            summary='配置把优先级交给环境时的处理叶子。',
            premise='仓库配置明确把优先级设为环境。',
            operation=('NODE_BODY l2-config-env-priority\n'
                       '沿用环境给出的优先级，不要改成文件优先。'),
            verification='再次读取配置，确认优先级仍是 env。',
        ),),
        parent_summary_note='涉及配置优先级时，展开该检查并先读取环境输出，再选择子节点。',
        parent_body_note='若任务要判断配置优先级，展开标题为读取配置优先级来自文件还是环境的检查。环境输出返回之前不要打开叶子。',
        candidate_title='文件优先于环境的配置',
        candidate_summary='配置文件把优先级设为 file 时的处理叶子。',
    )
