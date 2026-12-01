.section .text
.global _start

print_input:
	sub		$0x8, %rsp
	mov		-0x08(%rbp), %rdi
	mov		-0x10(%rbp), %rsi
	call	print_string
	add		$0x8, %rsp
	ret


get_3_max_prod:
	# %rdi = array start
	# %rsi = array length
	# Zero the three largest values in the array
	push	$1					# Push result on the stack for alignment
	mov		$3, %r9
.L_get_3_max_prod__start:
	test	%r9, %r9
	jz		.L_get_3_max_prod__end
	call	array_argmax_u32
	movl	$0, (%rdi, %rax, 4)	# Zero id occurence once it is used
	mov		%rsi, %rdx
	sub		%rax, %rdx
	dec		%rdx				# %rdx = id from array index
	mov		(%rsp), %rax
	imul	%rdx, %rax
	mov		%rax, (%rsp)
	dec		%r9
	jmp		.L_get_3_max_prod__start
.L_get_3_max_prod__end:
	pop		%rax
	ret


_start:
	mov		%rsp, %rbp			# Initialise stack base pointer
	sub		$0x20, %rsp
	#      (%rbp) = argc
	# -0x08(%rbp) = input start
	# -0x10(%rbp) = input length
	# -0x18(%rbp) = part 1 result
	# -0x20(%rbp) = part 2 result
	# -0x24(%rbp) = array start
	#       %rsp  = array end (inclusive: %rsp is in the array)
	# Uses the stack to store the dense array.
	# What are you gonna do?

	movl	(%rbp), %edi		# int argc
	cmpl	$2, %edi
	jne		__wrong_argc
	mov		16(%rbp), %rdi		# const char *filename = argv[1]
	lea		-0x08(%rbp), %rsi
	lea		-0x10(%rbp), %rdx
	call	open_file

	# call	print_input
	# =================

	movq	-0x08(%rbp), %rbx
.L_parse_line:
	mov		-0x08(%rbp), %rsi	# %rsi = memory start
	add		-0x10(%rbp), %rsi	# 		+ length = memory end
	cmp		%rsi, %rbx
	jge	 	.L_end_parse

	mov		%rsp, %r8			# Realign the stack before call
	and		$-16, %rsp
	mov		%rbx, %rdi			# %rdi = buffer start
	sub		%rdi, %rsi			# %rsi = buffer length
	call	parse_u64			# %rax = id
	mov		%r8, %rsp			# Undo stack alignment
	lea		1(%rdi), %rbx		# Advance %rbx and skip newline
	shl		$2, %rax			# %rax = id * 4 bytes
	lea		-0x24(%rbp), %rdi	# %rdi = array start
	sub		%rax, %rdi			# %rdi = id location in array
.L_array_resize:
	cmp		%rdi, %rsp
	jle		.L_array_large_enough
	sub		$4, %rsp
	movl	$0, (%rsp)
	jmp		.L_array_resize
.L_array_large_enough:
	incl	(%rdi)				# Increment id count
	jmp		.L_parse_line
.L_end_parse:
	# At this point, the stack contains the array of occurences of each id:
	# -0x24(%rbp) - 4 * id = occurence of id
	# Array ends at %rsp (inclusive)

	lea		-0x20(%rbp), %rsi
	sub		%rsp, %rsi
	shr		$2, %rsi			# %rbx = array size = number of ids = 1 + maximum id
	mov		%rsp, %rdi			# %rdi = array start
	and		$-16, %rsp			# Align stack pointer

	call	get_3_max_prod
	mov		%rax, -0x18(%rbp)

	call	array_argmax_u32
	mov		%ecx, %ebx			# %ebx = current max value
	xor		%rdx, %rdx
.L_replace_start:				# Replace all value with max - v
	cmp		%rsi, %rdx
	jge		.L_replace_end
	movl	(%rsp, %rdx, 4), %ecx
	test	%ecx, %ecx
	jz		.L_replace_skip
	movl	%ebx, %eax
	subl	%ecx, %eax
	movl	%eax, (%rsp, %rdx, 4)
.L_replace_skip:
	inc		%rdx
	jmp		.L_replace_start
.L_replace_end:

	call	get_3_max_prod
	mov		%rax, -0x20(%rbp)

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
