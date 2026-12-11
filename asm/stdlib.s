.section .text

################ CONSTANTS ################
SYS_WRITE	= 1
SYS_OPEN	= 2
SYS_CLOSE	= 3
SYS_FSTAT	= 5
SYS_MMAP	= 9
SYS_MUNMAP	= 11
SYS_BRK		= 12
SYS_EXIT	= 60

STDOUT		= 1
###########################################


.global print_string
print_string:
	# Buffer start in %rdi, buffer length in %rsi
	# Uses %rax, %rdi, %rsi + syscall
	mov     $SYS_WRITE, %rax
	mov		%rsi, %rdx
	mov		%rdi, %rsi
	mov     $STDOUT, %rdi
	syscall
	test	%rax, %rax
	js		__syscall_error
	ret


.global print_u64
print_u64:
	# Print %rdi as an unsigned 64 bit integer
	# Uses %rax, %rdi, %rsi, %rdx + syscall
	push	%rbp			# Save stack
	mov		%rsp, %rbp

	mov 	%rdi, %rax		# %rax = N
	mov		$10, %rsi		# %rsi = 10 (divisor)
	sub		$1, %rsp		# Push new line onto the stack
	movb	$'\n', (%rsp)	#
.L_print_u64__start_divide:
	xor 	%rdx, %rdx
	div		%rsi			# Unsigned divide %rdx:%rax by %rsi, quotient in %rax, remainder in %rdx
	add		$'0', %rdx		# Get char from digit
	dec		%rsp			# Push char onto the stack
	movb	%dl, (%rsp)		#
	test	%rax, %rax		# Stop when N = 0
	jnz		.L_print_u64__start_divide

	mov		%rsp, %rdi		# String starts at the top of the stack
	mov		%rbp, %rsi		# String len is the stack frame length:
	sub		%rsp, %rsi		# 	%rbp - %rsp (stack grows down)

	and 	$-16, %rsp		# Align stack to 16 bytes
	call	print_string

	mov		%rbp, %rsp		# Restore stack
	pop		%rbp
	ret


.global print_i64
print_i64:
	# Print %rdi as a signed 64 bit integer
	# Uses %rax, %rdi, %rsi, %rdx + syscall
	sub		$0x8, %rsp
	test	%rdi, %rdi
	jns		.L_print_i64__positive	# if negative: flip sign and print leading '-'
	neg		%rdi
	push	%rdi					# Stash %rdi
	push	$'-'
	mov		%rsp, %rdi
	mov		$1, %rsi
	call	print_string
	add		$0x8, %rsp
	pop		%rdi
.L_print_i64__positive:
	call	print_u64
	add		$0x8, %rsp
	ret


.global parse_sized_u64
parse_sized_u64:
	# Buffer start in %rdi, buffer length in %rsi
	# Uses %rax, %rdi, %rsi, %rdx, %rcx
	xor		%rax, %rax						# %rax = N
	mov		$10, %rcx						# %rcx = 10 (base)
.L_parse_sized_u64__start_parse:
	test	%rsi, %rsi						# while string not empty
	jz		.L_parse_sized_u64__end_parse
	mul		%rcx							# %rax *= 10
	movb	(%rdi), %dl						# Get char
	sub		$'0', %rdx						# Convert to digit
	add		%rdx, %rax						# %rax += %rdx
	inc		%rdi							# Pop char
	dec		%rsi							#
	jmp		.L_parse_sized_u64__start_parse
.L_parse_sized_u64__end_parse:
	ret


.global parse_sized_i64
parse_sized_i64:
	# Buffer start in %rdi, buffer length in %rsi
	# Uses %rax, %rdi, %rsi, %rdx, %rcx
	cmpb	$'-', (%rdi)		# if leading '-', save flag and skip first char
	pushf
	jne		.L_parse_sized_i64__positive
	inc		%rdi
	dec		%rsi
.L_parse_sized_i64__positive:
	call	parse_sized_u64
	popf
	jne		.L_parse_sized_i64__return
	neg		%rax				# Appliy minus sign if leading '-'
.L_parse_sized_i64__return:
	ret


.global parse_u64
parse_u64:
	# Buffer start in %rdi, buffer length in %rsi
	# Stop parsing upon reading a non digit char or reaching buffer end.
	# %rdi point to after the integer on output.
	# Uses %rax, %rdi, %rsi, %rdx, %rcx
	xor		%rax, %rax		# %rax = N
	mov		$10, %rcx		# %rcx = 10 (base)
.L_parse_u64__start_parse:
	test	%rsi, %rsi
	jz		.L_parse_u64__end_parse
	movb    (%rdi), %dl		# Get char
	cmpb	$'0', %dl
	jl	 	.L_parse_u64__end_parse
	cmpb	$'9', %dl
	jg		.L_parse_u64__end_parse
	mul		%rcx			# %rax *= 10
	movb    (%rdi), %dl		# Get char (lost after mul, could use another register instead)
	sub		$'0', %rdx		# Convert to digit
	add		%rdx, %rax		# %rax += %rdx
	inc		%rdi			# Pop char
	dec		%rsi
	jmp		.L_parse_u64__start_parse
.L_parse_u64__end_parse:
	ret


.global parse_i64
parse_i64:
	# Buffer start in %rdi, buffer length in %rsi
	# Stop parsing upon reading a non digit char or reaching buffer end.
	# %rdi point to after the integer on output.
	# Uses %rax, %rdi, %rsi, %rdx
	cmpb	$'-', (%rdi)		# if leading '-', save flag and skip first char
	pushf
	jne		.L_parse_i64__positive
	inc		%rdi
	dec		%rsi
.L_parse_i64__positive:
	call	parse_u64
	popf
	jne		.L_parse_i64__return
	neg		%rax				# Appliy minus sign if leading '-'
.L_parse_i64__return:
	ret


.global	max_u64
max_u64:
	# %rax = max(%rdi, %rsi)
	# Uses %rax
	mov		%rsi, %rax
	cmp		%rsi, %rdi
	cmova	%rdi, %rax
	ret

.global	max_i64
max_i64:
	# %rax = max(%rdi, %rsi)
	# Uses %rax
	mov		%rsi, %rax
	cmp		%rsi, %rdi
	cmovg	%rdi, %rax
	ret

.global	min_u64
min_u64:
	# %rax = min(%rdi, %rsi)
	# Uses %rax
	mov		%rsi, %rax
	cmp		%rsi, %rdi
	cmovb	%rdi, %rax
	ret

.global	min_i64
min_i64:
	# %rax = min(%rdi, %rsi)
	# Uses %rax
	mov		%rsi, %rax
	cmp		%rsi, %rdi
	cmovl	%rdi, %rax
	ret


.global line_length
line_length:
	# Returns the line length without the trailing newline,
	# or the buffer size if it does not contain any newline.
	# Buffer start in %rdi, buffer length in %rsi
	# Stop parsing upon reading a newline '\n' = 0xa = 10 or reaching buffer end.
	# %rdi point to after the line end on output which may be after the buffer
	# if it does not contain any newline.
	# Uses %rax, %rdi, %rsi, %rdi, %rdx
	mov		%rdi, %rax
	add		%rdi, %rsi
.L_line_length__start:
	cmp		%rsi, %rdi
	jge		.L_line_length__end
	movb	(%rdi), %dl
	cmpb	$'\n', %dl
	je		.L_line_length__end
	inc		%rdi
	jmp		.L_line_length__start
.L_line_length__end:
	mov		%rdi, %rsi
	sub		%rax, %rsi
	mov		%rsi, %rax
	inc		%rdi
	ret


.global copy_string
copy_string:
	# %rdi: destination start
	# %rsi: source start
	# %rdx: string length
	# Uses %rax, %rcx, preserves other registers
	mov		%rdx, %rax
.L_copy_string__start:
	test	%rax, %rax
	jz		.L_copy_string__end
	movb	(%rsi), %cl
	movb	%cl, (%rdi)
	inc		%rdi
	inc		%rsi
	dec		%rax
	jmp		.L_copy_string__start
.L_copy_string__end:
	sub		%rdx, %rdi
	sub		%rdx, %rsi
	ret


.global count_char
count_char:
	# %rsi: buffer start
	# %rsi: buffer length
	# %dl: char
	# uses %rax, %rdi, %rsi, preserves other registers
	xor		%rax, %rax
	add		%rdi, %rsi
.L_count_char__start:
	cmp		%rsi, %rdi
	jge		.L_count_char__end
	inc		%rdi
	cmpb	%dl, -1(%rdi)
	jne		.L_count_char__start
	inc		%rax
	jmp		.L_count_char__start
.L_count_char__end:
	ret


.global fill_buffer_char
fill_buffer_char:
	# %rdi: buffer start
	# %rsi: buffer length
	# %dl: char
	# uses %rax, %rdi, %rsi, preserves other registers
	add		%rdi, %rsi
.L_fill_buffer__start:
	cmp		%rsi, %rdi
	jge		.L_fill_buffer_char__end
	movb	%dl, (%rdi)
	inc		%rdi
	jmp		.L_fill_buffer__start
.L_fill_buffer_char__end:
	ret


.global array_argmax_u32
array_argmax_u32:
	# %rdi: array start
	# %rsi: array length
	# Returns the maximum value index in %rax, or 0 if array is empty
	# On output, %rcx is the corresponding maximum, or 0 if array is empty
	# Uses %rax, %rdx, %rcx, %r8, preserves other registers
	xor		%rax, %rax				# Argmax
	xorl	%ecx, %ecx				# Current max
	xor		%rdx, %rdx				# Current index
.L_array_argmax_u32__start:
	cmp		%rsi, %rdx
	jge		.L_array_argmax_u32__end
	movl	(%rdi, %rdx, 4), %r8d
	cmpl	%ecx, %r8d
	cmovg	%r8d, %ecx
	cmovg	%rdx, %rax
	inc		%rdx
	jmp		.L_array_argmax_u32__start
.L_array_argmax_u32__end:
	ret


.global reverse_64b_array
reverse_64b_array:
	# %rdi: array start
	# %rsi: array length
	# Uses %rax, %rdi, %rsi, %rdx
	lea		-8(%rdi, %rsi, 8), %rsi 	# %rsi points at last element
.L_reverse_64b_array__start:
	cmp		%rsi, %rdi
	jge		.L_reverse_64b_array__end
	mov		(%rsi), %rax
	mov		(%rdi), %rdx
	mov		%rdx, (%rsi)
	mov		%rax, (%rdi)
	add		$8, %rdi
	sub		$8, %rsi
	jmp		.L_reverse_64b_array__start
.L_reverse_64b_array__end:
	ret


.global sort_i64_array
sort_i64_array:											# Gnome sort
	# %rdi: array start
	# %rsi: array length
	# Uses %rax, %rdx, %rcx, preserves other registers
	mov		$1, %rax									# %rax = pos
.L_sort_i64_array__while:								# while %rax < %rsi
	cmp		%rsi, %rax
	jge		.L_sort_i64_array__end

	test	%rax, %rax
	jz		.L_sort_i64_array__increment_pos
	mov		-0x0(%rdi, %rax, 8), %rdx					# %rdx = a[pos]
	mov		-0x8(%rdi, %rax, 8), %rcx					# %rcx = a[pos - 1]
	cmp		%rcx, %rdx
	jge		.L_sort_i64_array__increment_pos

	mov		%rcx, -0x0(%rdi, %rax, 8)
	mov		%rdx, -0x8(%rdi, %rax, 8)
	dec		%rax
	jmp		.L_sort_i64_array__while

.L_sort_i64_array__increment_pos:
	inc		%rax
	jmp		.L_sort_i64_array__while

.L_sort_i64_array__end:
	ret


.global open_file
open_file:
	# %rdi = const char *file_path
	# %rsi = void **addr, return address for mapped memory address
	# %rdx = size_t *length, return address for mapped memory length
	# Uses %rax, %rdi, %rsi, %rdx, %r10, %r8, %r9 + syscall

	push	%rbp
	mov		%rsp, %rbp

	sub		$0xb0, %rsp
	# -0x08(%rbp) = void**, return address for mapped memory address
	# -0x10(%rbp) = size_t*, return address for mapped memory length
	# -0xa0(%rbp) = struct stat statbuf
	# 	--> -0x70(%rbp) = size_t length
	# -0xa4(%rbp) = int fd

	mov		%rsi, -0x08(%rbp)		# Save return address for mapped memory address
	mov		%rdx, -0x10(%rbp)		# Save return address for mapped memory length

	mov		$SYS_OPEN, %rax			# open
	xor		%rsi, %rsi				# int flags = O_RDONLY
	syscall
	cmp		$-2, %rax				# -ENOENT: file does not exists
	je		__file_does_not_exists
	test	%rax, %rax
	js		__syscall_error
	movl	%eax, -0xa4(%rbp)

	mov		$SYS_FSTAT, %rax		# stat
	movl	-0xa4(%rbp), %edi		# int fd
	lea		-0xa0(%rbp), %rsi		# struct stat *statbuf
	syscall
	test	%rax, %rax
	js		__syscall_error
	mov		-0x10(%rbp), %rdi		# Save mapped memory length
	mov		-0x70(%rbp), %rax
	mov		%rax, (%rdi)

	mov		$SYS_MMAP, %rax			# mmap
	xor		%rdi, %rdi				# addr, NULL means kernel choses
	mov		-0x70(%rbp), %rsi		# size_t length
	mov		$1, %rdx				# int prot = PROT_READ
	mov		$2, %r10				# int flags = MAP_PRIVATE
	movl	-0xa4(%rbp), %r8d		# int fd
	xor		%r9, %r9				# off_t offset
	syscall
	cmp		$-1, %rax
	je		__syscall_error
	mov		-0x08(%rbp), %rdi		# Save mapped memory address
	movq	%rax, (%rdi)

	mov		$SYS_CLOSE, %rax		# close
	movl	-0xa4(%rbp), %edi		# int fd
	syscall
	test	%rax, %rax
	js		__syscall_error

	mov		%rbp, %rsp
	pop		%rbp
	ret


.global close_file
close_file:
	# %rdi = mmap memory address, %rsi = file size
	# Uses %rax, %rdi, %rsi + syscall
	mov		$SYS_MUNMAP, %rax	# munmap
	syscall
	test	%rax, %rax
	js		__syscall_error
	ret


.global allocate_memory
allocate_memory:
	# %rdi = size in bytes
	# Returns the allocated memory in %rax
	# Uses %rax, %rdi, %rsi
	mov		%rdi, %rsi

	mov		$SYS_BRK, %rax
	xor		%rdi, %rdi
	syscall
	cmp		$-1, %rax
	je		__syscall_error
	mov		%rax, %rdx			# %rdx = current program break

	mov		$SYS_BRK, %rax
	lea		(%rdx, %rsi), %rdi
	syscall
	cmp		$-1, %rax
	je		__syscall_error
	cmp		%rdi, %rax
	jne		.L_allocate_memory__failure

	mov		%rdx, %rax
	ret
.L_allocate_memory__failure:
	sub		$0x8, %rsp
	lea		memory_allocation_failure_msg(%rip), %rdi
	mov		$memory_allocation_failure_msg_len, %rsi
	call	print_string

	mov		$SYS_EXIT, %rax
	mov		$1, %rdi
	syscall


__file_does_not_exists:
	push	%rax
	sub		$0x8, %rsp								# For stack alignment
	lea		file_does_not_exists_msg(%rip), %rdi
	mov		$file_does_not_exists_msg_len, %rsi
	call	print_string
	add		$0x8, %rsp
	pop		%rax

__syscall_error:
	push	%rax
	sub		$0x8, %rsp								# For stack alignment
	lea		syscall_error_msg(%rip), %rdi
	mov		$syscall_error_msg_len, %rsi
	call	print_string

	mov		8(%rsp), %rdi
	neg		%rdi
	call	print_u64

	mov		8(%rsp), %rdi
	neg		%rdi
	mov		$SYS_EXIT, %rax
	syscall


.section .data
syscall_error_msg:
	.ascii "ERROR: syscall returned with code "
syscall_error_msg_len = . - syscall_error_msg
file_does_not_exists_msg:
	.ascii "ERROR: file does not exist.\n"
file_does_not_exists_msg_len = . - file_does_not_exists_msg
memory_allocation_failure_msg:
	.ascii "ERROR: memory allocation failure.\n"
memory_allocation_failure_msg_len = . - memory_allocation_failure_msg
