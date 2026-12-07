.section .text
.global _start

# struct {			// size = 0x9
#     int a;		// 0x0
#     int b;		// 0x4
#     char kind; 	// 0x8, one of 'a', '*', '/', 'r', 'o', 'b'
# } Operation

parse_operation:
	# %rdi: buffer start
	# %rsi: buffer end, although it is assumes it contains a full operation
	# %rdx: Operation *output

	inc		%rdi			# Skip leading '['
	cmpb	$'o', (%rdi)
	je		.L_parse_operation__oct
	cmpb	$'b', (%rdi)
	je		.L_parse_operation__bksp
	cmpb	$'*', (%rdi)
	je		.L_parse_operation__mul
	cmpb	$'/', (%rdi)
	je		.L_parse_operation__div

	push	%rdx
	call	parse_u64
	pop		%rdx
	movl	%eax, 0x0(%rdx)
	cmpb	$'-', (%rdi)
	je		.L_parse_operation__r
	movb	$'a', 0x8(%rdx)
	ret

.L_parse_operation__oct:
	movb	$'o', 0x8(%rdx)
	ret
.L_parse_operation__bksp:
	movb	$'b', 0x8(%rdx)
	ret
.L_parse_operation__mul:
	movb	$'*', 0x8(%rdx)
	inc		%rdi
	push	%rdx
	call	parse_u64
	pop		%rdx
	movl	%eax, 0x0(%rdx)
	ret
.L_parse_operation__div:
	movb	$'/', 0x8(%rdx)
	inc		%rdi
	push	%rdx
	call	parse_u64
	pop		%rdx
	movl	%eax, 0x0(%rdx)
	ret
.L_parse_operation__r:
	movb	$'r', 0x8(%rdx)
	add		$2, %rdi			# Skip "->"
	push	%rdx
	call	parse_u64
	pop		%rdx
	movl	%eax, 0x4(%rdx)
	ret


apply_operation:
	# %rdi:	n
	# %rsi: Operation *op

	cmpb	$'a', 0x8(%rsi)
	je		.L_apply_operation__a
	cmpb	$'*', 0x8(%rsi)
	je		.L_apply_operation_mul
	cmpb	$'/', 0x8(%rsi)
	je		.L_apply_operation_div
	cmpb	$'r', 0x8(%rsi)
	je		.L_apply_operation_r
	cmpb	$'o', 0x8(%rsi)
	je		.L_apply_operation_o

.L_apply_operation_b:
	mov		%rdi, %rax
	xor		%rdx, %rdx
	mov		$10, %rcx
	div		%rcx
	ret
.L_apply_operation__a:
	imul	$10, %rdi
	add		0x0(%rsi), %rdi
	mov		%rdi, %rax
	ret
.L_apply_operation_mul:
	imul	0x0(%rsi), %rdi
	mov		%rdi, %rax
	ret
.L_apply_operation_div:
	xor		%rdx, %rdx
	mov		%rdi, %rax
	mov		0x0(%rsi), %rcx
	div		%rcx
	ret
.L_apply_operation_r:
.L_apply_operation_o:
	ret



print_input:
	sub		$0x8, %rsp
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	add		$0x8, %rsp
	ret

_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x20, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result

	movl	(%rbp), %edi		# int argc
	cmpl	$2, %edi
	jne		__wrong_argc
	mov		16(%rbp), %rdi		# const char *filename = argv[1]
	lea		-0x08(%rbp), %rsi
	lea		-0x10(%rbp), %rdx
	call	open_file

	# call	print_input
	# =================

	mov		$40000, %rdi
	call	allocate_memory
	mov		%rax, %rbx			# %rbx = int numbers[10000]

	mov		%rbx, %rdi
	mov		$40000, %rsi
	xorb	%dl, %dl
	call	fill_buffer_char	# zero initialize numbers

	# =================
	lea		part_1_msg(%rip), %rdi
	mov		$part_1_msg_len, %rsi
	call 	print_string
	mov		-0x18(%rbp), %rdi
	call	print_u64

	lea		part_2_msg(%rip), %rdi
	mov		$part_2_msg_len, %rsi
	call 	print_string
	mov		-0x20(%rbp), %rdi
	call	print_u64

	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	close_file

	mov		$60, %rax
	xor		%rdi, %rdi
	syscall

__wrong_argc:
	push	%rdi
	lea		wrong_argc_msg(%rip), %rdi
	mov		$wrong_argc_msg_len, %rsi
	call	print_string

	pop		%rdi
	dec		%rdi
	call	print_u64

	mov		$60, %rax
	mov		$1, %rdi
	syscall


.section .data
part_1_msg:
	.ascii "Part 1: "
part_1_msg_len = . - part_1_msg
part_2_msg:
	.ascii "Part 2: "
part_2_msg_len = . - part_2_msg

wrong_argc_msg:
	.ascii "ERROR: Wrong number of arguments. Expected 1 but got "
wrong_argc_msg_len = . - wrong_argc_msg
