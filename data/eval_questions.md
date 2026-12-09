# RAG Evaluation Set — Operating Systems, Module 1

**Corpus:** Operating Systems Module 1 notes (Silberschatz-style), 61 pages, ~11,300 words of extractable text.
**Chunks:** 20 chunks (M1-C001–M1-C020), split by section, roughly 400–700 words each, stored in `module1_chunks.json`.
**Purpose:** Retrieval evaluation for the December RAG artefact. Each question below is answered from the notes only; the gold answer and the source section are given so that a retrieved chunk can be checked for whether it contains the material needed to answer correctly.

The module spans five textbook chapters: Ch. 1 (Introduction), Ch. 2 (Operating-System Structures), Ch. 3 (Processes), Ch. 4 (Threads), and Ch. 6 (CPU Scheduling). Questions are spread across all of them and mix definition, explanation/process, and comparison types.

---

## Chapter 1 — Introduction

**Q1. Into what four components can a computer system be divided, and what is the operating system's role among them?**
Gold answer: The four components are the hardware, the operating system, the application programs, and the users. The operating system controls the hardware and coordinates its use among the various application programs for the various users.
Source section: 1.1 What Operating Systems Do

**Q2. How does the user view of an operating system differ from the system view?**
Gold answer: In the user view, the system is judged through its interface — for a single user, the operating system is designed mostly for ease of use, with some attention paid to performance and none paid to resource utilization. In the system view, the operating system is a resource allocator managing resources such as CPU time, memory space, file-storage space, and I/O devices, and a control program that manages the execution of user programs to prevent errors and improper use of the computer.
Source section: 1.1.1 User View; 1.1.2 System View

**Q3. What are the three main advantages of multiprocessor systems?**
Gold answer: Increased throughput — more work done in less time, though overhead in keeping the parts working correctly and contention for shared resources lower the expected gain. Economy of scale — they can share peripherals, mass storage, and power supplies, so they cost less than equivalent multiple single-processor systems. Increased reliability — if one processor fails, the system only slows down rather than halting, because the remaining processors pick up a share of the failed processor's work.
Source section: 1.3.2 Multiprocessor Systems

**Q4. What is the difference between symmetric and asymmetric multiprocessing?**
Gold answer: In asymmetric multiprocessing, each processor is assigned a specific task; a boss processor controls the system and schedules and allocates work to the worker processors, defining a boss–worker relationship. In symmetric multiprocessing (SMP), each processor performs all tasks within the operating system, all processors are peers, and no boss–worker relationship exists between processors.
Source section: 1.3.2 Multiprocessor Systems

**Q5. How does time sharing differ from multiprogramming?**
Gold answer: Multiprogramming increases CPU utilization by organizing jobs so the CPU always has one to execute: several jobs are kept in memory, and when a job has to wait (for example, for an I/O operation), the operating system switches to and executes another job, so the CPU is never idle. Time sharing (or multitasking) is a logical extension of multiprogramming in which the CPU executes multiple jobs by switching among them so frequently that users can interact with each program while it is running.
Source section: 1.4 Operating-System Structure

**Q6. How does dual-mode operation protect the operating system, and what role does the mode bit play?**
Gold answer: A mode bit in the hardware indicates the current mode — kernel (0) or user (1) — and machine instructions that may cause harm are designated privileged instructions, which the hardware allows to be executed only in kernel mode. If a privileged instruction is attempted in user mode, the hardware does not execute it but treats it as illegal and traps it to the operating system; the system switches to kernel mode whenever the operating system gains control (e.g. via a system call, trap, or interrupt) and always switches back to user mode before passing control to a user program.
Source section: 1.5.1 Dual-Mode and Multimode Operation

## Chapter 2 — Operating-System Structures

**Q7. Which services does an operating system provide for users and programs? Name the main ones.**
Gold answer: For users and programs: user interfaces, program execution, I/O operations, file-system manipulation, communications, and error detection. For the efficient operation of the system itself: resource allocation, accounting, and protection and security.
Source section: 2.1 Operating-System Services

**Q8. What is a system call, and why do most programmers use an API instead of invoking system calls directly?**
Gold answer: System calls provide a means for user or application programs to call upon the services of the operating system, and are generally written in C or C++. Most programmers instead use an Application Programming Interface (API), because using APIs rather than direct system calls provides greater program portability between different systems; the API makes the appropriate system calls through the system-call interface, using a table lookup to access specific numbered system calls.
Source section: 2.3 System Calls

**Q9. What are the six major categories of system calls?**
Gold answer: Process control, file management, device management, information maintenance, communication, and protection.
Source section: 2.4 Types of System Calls

**Q10. For communication system calls, when is message passing the better approach and when is shared memory the better approach?**
Gold answer: Message passing is simpler and easier, particularly for inter-computer communications, and is generally appropriate for small amounts of data. Shared memory is faster, and is generally the better approach where large amounts of data are to be shared, particularly when most processes are reading the data rather than writing it, or when only one or a small number of processes need to change any given data item.
Source section: 2.4.5 Communication

## Chapter 3 — Processes

**Q11. What is the difference between a program and a process?**
Gold answer: A program is a passive entity, such as a file containing a list of instructions stored on disk (often called an executable file). A process is an active entity, with a program counter specifying the next instruction to execute and a set of associated resources; a program becomes a process when an executable file is loaded into memory.
Source section: 3.1.1 The Process

**Q12. What are the parts of a process in memory?**
Gold answer: The text section (the program code, including the current activity as represented by the value of the program counter and the contents of the processor's registers), the process stack (temporary data such as function parameters, return addresses, and local variables), the data section (global variables), and the heap (memory that is dynamically allocated during process run time).
Source section: 3.1.1 The Process

**Q13. What are the five states a process can be in?**
Gold answer: New — the process is being created. Running — instructions are being executed. Waiting — the process is waiting for some event to occur, such as an I/O completion or reception of a signal. Ready — the process is waiting to be assigned to a processor. Terminated — the process has finished execution.
Source section: 3.1.2 Process State

**Q14. What information does the process control block (PCB) contain?**
Gold answer: Process state; program counter (the address of the next instruction to be executed); CPU registers; CPU-scheduling information (a process priority, pointers to scheduling queues, and other scheduling parameters); memory-management information (such as the base and limit registers and the page tables or segment tables); accounting information (amount of CPU and real time used, time limits, account numbers, and so on); and I/O status information (the list of I/O devices allocated to the process, a list of open files, and so on).
Source section: 3.1.3 Process Control Block

**Q15. How do the long-term, short-term, and medium-term schedulers differ?**
Gold answer: The long-term scheduler (job scheduler) selects processes from the pool (job queue) and loads them into memory for execution; it executes much less frequently, so it can take more time to decide which process to select. The short-term scheduler selects a new process for the CPU from the ready queue and must execute frequently, since a process may execute for only a few milliseconds before waiting for an I/O request. The medium-term scheduler removes a process from memory (and from active contention for the CPU) to reduce the degree of multiprogramming — swapping — and later reintroduces it into memory so its execution continues where it left off.
Source section: 3.2.2 Schedulers

**Q16. What is a context switch, and what information does it involve?**
Gold answer: When an interrupt occurs, the system saves the current context of the process running on the CPU so it can restore that context later, suspending and then resuming the process; this state save and state restore is called context switching. The context is represented in the PCB of the process and includes the value of the CPU registers, the process state, and memory-management information.
Source section: 3.2.3 Context Switch

**Q17. In UNIX, how does fork() create a new process, and how do the parent and child distinguish each other afterwards?**
Gold answer: A new process is created by the fork() system call and consists of a copy of the address space of the original process; both the parent and the child then execute concurrently. The return code for fork() is zero for the new (child) process, whereas the (nonzero) process identifier of the child is returned to the parent.
Source section: 3.3.1 Process Creation

**Q18. What are the two fundamental models of inter-process communication, and how do they differ?**
Gold answer: In the shared-memory model, a region of memory shared by cooperating processes is established, and processes exchange information by reading and writing data in the shared areas; the form and location of the data are determined by the processes, not the operating system, and the processes are responsible for not writing to the same location simultaneously. In the message-passing model, processes communicate and synchronize their actions by exchanging messages (send and receive operations) without sharing the same address space, which is useful in a distributed environment where processes may reside on different computers.
Source section: 3.4 Inter-process Communication; 3.4.1 Shared Memory; 3.4.2 Message Passing

**Q19. What are the three ways the queue in a message-passing link can be implemented (buffering)?**
Gold answer: Zero capacity — the queue has a maximum length of zero, so the link cannot have any messages waiting in it (a message system with no buffering). Bounded capacity — the queue has finite length n, so at most n messages can reside in it. Unbounded capacity — the queue's length is potentially infinite, so any number of messages can wait in it and the sender never blocks.
Source section: 3.4.2.3 Buffering

## Chapter 4 — Threads

**Q20. What is a thread, and what does each thread have of its own versus what it shares with the other threads of its process?**
Gold answer: A thread is a basic unit of CPU utilization, consisting of a program counter, a stack, and a set of registers, and a thread ID. In a multithreaded process, each thread has its own program counter, stack, and set of registers, but the threads share common code, data, and certain structures such as open files.
Source section: 4.1 Overview

**Q21. What are the four major benefits of multithreading?**
Gold answer: Responsiveness — one thread may provide rapid response while other threads are blocked or slowed down doing intensive calculations. Resource sharing — threads share common code, data, and other resources by default, allowing multiple tasks to be performed simultaneously in a single address space. Economy — creating and managing threads, and context switches between them, is much faster than performing the same tasks for processes. Scalability — the execution of a multithreaded application may be split amongst available processors, whereas a single-threaded process can only run on one CPU.
Source section: 4.1.2 Benefits

**Q22. What is the difference between data parallelism and task parallelism?**
Gold answer: Data parallelism divides the data up amongst multiple cores (threads) and performs the same task on each subset of the data — for example, dividing a large image into pieces and performing the same digital image processing on each piece on different cores. Task parallelism divides the different tasks to be performed among the different cores and performs them simultaneously. In practice, programs use some hybrid combination of the two.
Source section: 4.2.2 Types of Parallelism

**Q23. Compare the many-to-one, one-to-one, and many-to-many multithreading models.**
Gold answer: In the many-to-one model, many user-level threads are mapped onto a single kernel thread: thread management by the library in user space is very efficient, but if a blocking system call is made the entire process blocks, and a single kernel thread can operate on only one CPU. In the one-to-one model, a separate kernel thread handles each user thread, which overcomes the blocking and multiple-CPU problems but involves more overhead, so most implementations limit how many threads can be created. The many-to-many model multiplexes any number of user threads onto an equal or smaller number of kernel threads, combining the best features of both: no restriction on the number of threads, blocking system calls do not block the entire process, and processes can be split across multiple processors.
Source section: 4.3 Multithreading Models; 4.3.1 Many-To-One Model; 4.3.2 One-To-One Model; 4.3.3 Many-To-Many Model

## Chapter 6 — CPU Scheduling

**Q24. What is the CPU–I/O burst cycle?**
Gold answer: Almost all processes alternate between two states in a continuing cycle: a CPU burst of performing calculations, and an I/O burst, waiting for data transfer in or out of the system. CPU bursts vary from process to process, and from program to program.
Source section: 6.1.1 CPU-I/O Burst Cycle

**Q25. Under which four conditions do CPU-scheduling decisions take place, and when is a system non-preemptive?**
Gold answer: Scheduling decisions take place when (1) a process switches from the running state to the waiting state, (2) a process switches from the running state to the ready state, (3) a process switches from the waiting state to the ready state, and (4) a process terminates. If scheduling takes place only under conditions 1 and 4 — where there is no choice and a new process must be selected — the system is non-preemptive (cooperative): once a process starts running it keeps running until it either voluntarily blocks or finishes; otherwise the system is preemptive.
Source section: 6.1.3 Preemptive Scheduling

**Q26. What does the dispatcher do, and what is dispatch latency?**
Gold answer: The dispatcher is the module that gives control of the CPU to the process selected by the scheduler; this involves switching context, switching to user mode, and jumping to the proper location in the newly loaded program. The time consumed by the dispatcher is known as dispatch latency, and the dispatcher must be as fast as possible because it is run on every context switch.
Source section: 6.1.4 Dispatcher

**Q27. What is the convoy effect in FCFS scheduling?**
Gold answer: When one CPU-intensive process blocks the CPU, a number of I/O-intensive processes can get backed up behind it, leaving the I/O devices idle. When the CPU hog finally relinquishes the CPU, the I/O processes pass through the CPU quickly, leaving the CPU idle while everyone queues up for I/O, and the cycle then repeats itself.
Source section: 6.3.1 First-Come First-Serve Scheduling, FCFS

**Q28. Why is SJF considered optimal, what is its main practical problem, and how do the notes propose estimating the next CPU burst?**
Gold answer: SJF picks the process with the shortest next CPU burst first and can be proven to be the fastest scheduling algorithm (minimum average waiting time — e.g. 7.0 ms versus 10.25 ms for FCFS on the same processes in the notes' example). Its important problem is that there is no way to know the length of the next CPU burst; the practical approach is to predict it from recent bursts using an exponential average, estimate[i+1] = alpha × burst[i] + (1 − alpha) × estimate[i], most commonly with alpha set to 0.5.
Source section: 6.3.2 Shortest-Job-First Scheduling, SJF

**Q29. How does the choice of time quantum affect Round Robin scheduling?**
Gold answer: If the time quantum is large enough, Round Robin reduces to the FCFS algorithm; if it is very small, each process gets 1/n of the processor time and the processes share the CPU equally, but a real system invokes overhead for every context switch, and the smaller the time quantum the more context switches there are. Most modern systems use a time quantum between 10 and 100 milliseconds, and context switch times are on the order of 10 microseconds, so the overhead is small relative to the time quantum.
Source section: 6.3.4 Round Robin Scheduling

**Q30. What major problem can priority scheduling suffer from, and what is the common solution?**
Gold answer: Priority scheduling can suffer from indefinite blocking, or starvation, in which a low-priority process can wait forever because there are always other jobs around that have higher priority. One common solution is aging, in which the priorities of jobs increase the longer they wait, so that a low-priority job will eventually have its priority raised high enough that it gets run.
Source section: 6.3.3 Priority Scheduling
