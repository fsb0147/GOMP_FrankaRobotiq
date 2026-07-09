import builtins
from .general_manip_ppo import GeneralManipPPO  # noqa: F401
from .general_manip_actorcritic import GeneralManipActorCritic  # noqa: F401
from .general_manip_distill import GeneralManipDistillation  # noqa: F401
from .general_manip_student_teacher import GeneralManipStudentTeacher  # noqa: F401

# for hydra to find the classes
builtins.GeneralManipPPO = GeneralManipPPO
builtins.GeneralManipActorCritic = GeneralManipActorCritic
builtins.GeneralManipDistillation = GeneralManipDistillation
builtins.GeneralManipStudentTeacher = GeneralManipStudentTeacher
