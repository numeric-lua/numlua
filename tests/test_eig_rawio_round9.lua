--
-- Complex eig/eigvals, isposinf/isneginf rejection, complex fromfile/tofile.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_matrix(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function complex_diag(values)
  local size = values:numel()
  local list = values:totable()
  local real, imag = {}, {}
  for row = 1, size do
    real[row], imag[row] = {}, {}
    for column = 1, size do
      real[row][column], imag[row][column] = 0, 0
    end
    real[row][row] = rawget(list[row], "real") or list[row][1] or list[row]
    imag[row][row] = rawget(list[row], "imag") or list[row][2] or 0
  end
  return complex_matrix(real, imag)
end

test("complex eig returns eigenvalues and eigenvectors", function()
  local matrix = complex_matrix({{1, 2}, {3, 4}}, {{0, 1}, {1, 0}})
  local values, vectors = numlua.linalg.eig(matrix)
  assert_true(values:is_complex())
  assert_true(vectors:is_complex())
  assert_shape(values, { 2 })
  assert_shape(vectors, { 2, 2 })
  local residual = matrix:matmul(vectors):sub(
    vectors:matmul(complex_diag(values))):abs():max():item()
  assert_true(residual < 1e-9)
  local rotation = complex_matrix({{0, -1}, {1, 0}},
    {{0, 0}, {0, 0}})
  local rv, rvec = numlua.linalg.eig(rotation)
  assert_near(numlua.sort(rv:real()):totable(), { 0, 0 }, 1e-9)
  assert_true(numlua.sort(rv:imag()):abs():min():item() > 0.999)
  assert_shape(rvec, { 2, 2 })
  local single = complex_matrix({{2, 0}, {0, 3}}, {{0, 1}, {-1, 0}},
    "float32")
  local sv, sw = numlua.linalg.eig(single)
  assert_eq(sv:dtype(), "complex64")
  assert_eq(sw:dtype(), "complex64")
  local batch = torch.stack({ matrix, rotation }, 1)
  local bv, bw = numlua.linalg.eig(batch)
  assert_shape(bv, { 2, 2 })
  assert_shape(bw, { 2, 2, 2 })
  assert_error(function()
    numlua.linalg.eig(complex_matrix({{1, 2, 3}, {4, 5, 6}},
      {{0, 0, 0}, {0, 0, 0}}))
  end, "square")
end)

test("complex eigvals matches eig values and supports batches", function()
  local matrix = complex_matrix({{1, 2, 3}, {4, 5, 6}, {7, 8, 10}},
    {{0, 1, 0}, {1, 0, 1}, {0, 1, 0}})
  local values = numlua.linalg.eigvals(matrix)
  local eig_values = numlua.linalg.eig(matrix)
  assert_shape(values, { 3 })
  assert_true(values:is_complex())
  local difference = numlua.sort(values:real()):sub(
    numlua.sort(eig_values:real())):abs():max():item()
  assert_true(difference < 1e-9)
  local batch = torch.stack({ matrix, matrix }, 1)
  local batch_values = numlua.linalg.eigvals(batch)
  assert_shape(batch_values, { 2, 3 })
  assert_true(batch_values:is_complex())
  local single = numlua.linalg.eigvals(complex_matrix({{2}}, {{3}},
    "float32"))
  assert_eq(single:dtype(), "complex64")
  assert_error(function()
    numlua.linalg.eigvals(complex_matrix({{1, 2}}, {{0, 0}}))
  end, "square")
end)

test("isposinf and isneginf reject complex inputs", function()
  local z = complex_matrix({ { 1, 2 } }, { { 3, 4 } })
  assert_error(function() numlua.isposinf(z) end, "complex inputs")
  assert_error(function() numlua.isneginf(z) end, "complex inputs")
  local values = numlua.array({ -math.huge, 0, math.huge },
    { dtype = "float64" })
  assert_tensor(numlua.isposinf(values), { false, false, true })
  assert_tensor(numlua.isneginf(values), { true, false, false })
end)

test("fromfile decodes complex raw and text modes", function()
  local raw_path = TMPDIR .. "/complex-fromfile.raw"
  local handle = assert(io.open(raw_path, "wb"))
  handle:write("\0\0\128\63\0\0\0\64")
  handle:close()
  local raw = numlua.fromfile(raw_path, { dtype = "complex64" })
  assert_dtype(raw, "complex64")
  assert_near(raw:real():get(1), 1, 1e-6)
  assert_near(raw:imag():get(1), 2, 1e-6)
  os.remove(raw_path)
  local text_path = TMPDIR .. "/complex-fromfile.txt"
  handle = assert(io.open(text_path, "w"))
  handle:write("1+2j,-3-4j\n")
  handle:close()
  local text_values = numlua.fromfile(text_path, {
    sep = ",", dtype = "complex128",
  })
  assert_dtype(text_values, "complex128")
  assert_near(text_values:real():totable(), { 1, -3 }, 1e-9)
  assert_near(text_values:imag():totable(), { 2, -4 }, 1e-9)
  local partial = numlua.fromfile(text_path, {
    sep = ",", dtype = "complex64", count = 1,
  })
  assert_shape(partial, { 1 })
  assert_dtype(partial, "complex64")
  os.remove(text_path)
  assert_error(function()
    numlua.fromfile(text_path, { sep = ",", dtype = "complex128" })
  end, "cannot open")
end)

test("tofile encodes complex raw and text modes", function()
  local tensor = complex_matrix({{1, -3}}, {{2, -4}})
  local raw_path = TMPDIR .. "/complex-tofile.raw"
  assert_true(numlua.tofile(raw_path, tensor))
  local handle = assert(io.open(raw_path, "rb"))
  local bytes = handle:read("*a")
  handle:close()
  assert_eq(bytes, numlua.tobytes(tensor))
  assert_eq(#bytes, 32)
  local restored = numlua.fromfile(raw_path, { dtype = "complex128" })
  assert_near(restored:real():totable(), { 1, -3 }, 0)
  assert_near(restored:imag():totable(), { 2, -4 }, 0)
  os.remove(raw_path)
  local text_path = TMPDIR .. "/complex-tofile.txt"
  assert_true(numlua.tofile(text_path, tensor, {
    sep = ",", format = "%.2f",
  }))
  handle = assert(io.open(text_path, "r"))
  local text = handle:read("*a")
  handle:close()
  assert_eq(text, "(1.00+2.00j),(-3.00-4.00j)\n")
  local roundtrip = numlua.fromfile(text_path, {
    sep = ",", dtype = "complex128",
  })
  assert_near(roundtrip:real():totable(), { 1, -3 }, 1e-9)
  assert_near(roundtrip:imag():totable(), { 2, -4 }, 1e-9)
  os.remove(text_path)
  assert_error(function()
    numlua.tofile(text_path, tensor, { sep = ",", format = 5 })
  end, "format")
end)
