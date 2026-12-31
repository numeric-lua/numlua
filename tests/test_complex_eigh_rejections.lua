--
-- Complex Hermitian eigh/eigvalsh and logaddexp/fmod rejections.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_matrix(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

local function complex_diag(values, dtype)
  local size = values:numel()
  local list = values:totable()
  local real, imag = {}, {}
  for row = 1, size do
    real[row], imag[row] = {}, {}
    for column = 1, size do
      real[row][column] = 0
      imag[row][column] = 0
    end
    real[row][row] = list[row]
  end
  return complex_matrix(real, imag, dtype)
end

test("eigvalsh returns one tensor for real inputs", function()
  local values = numlua.linalg.eigvalsh(
    numlua.array({ { 2, 0 }, { 0, 1 } }, { dtype = "float64" }))
  assert_tensor(values, { 1, 2 }, 1e-9)
  assert_eq(select("#", numlua.linalg.eigvalsh(
    numlua.array({ { 2, 0 }, { 0, 1 } }, { dtype = "float64" }))), 1)
end)

test("complex eigh returns sorted real eigenvalues and unitary vectors",
  function()
    local h = complex_matrix({ { 2, 0 }, { 0, 3 } }, { { 0, 1 }, { -1, 0 } })
    local values, vectors = numlua.linalg.eigh(h)
    assert_eq(values:dtype(), "float64")
    assert_true(not values:is_complex())
    assert_eq(vectors:dtype(), "complex128")
    assert_true(values:get(1) < values:get(2))
    local reconstructed = h:matmul(vectors):sub(
      vectors:matmul(complex_diag(values)))
    assert_true(reconstructed:abs():max():item() < 1e-10)
    local identity = vectors:conj():transpose(1, 2):matmul(vectors)
    local residual = identity:sub(complex_diag(
      numlua.ones(values:numel(), { dtype = "float64" })))
    assert_true(residual:abs():max():item() < 1e-10)
  end)

test("complex eigvalsh returns eigenvalues only and supports batches",
  function()
    local h1 = complex_matrix({ { 4, 1, 0 }, { 1, 3, -1 }, { 0, -1, 2 } },
      { { 0, 1, 0 }, { -1, 0, 0.5 }, { 0, -0.5, 0 } })
    h1 = h1:add(h1:conj():transpose(1, 2)):mul(0.5)
    local values = numlua.linalg.eigvalsh(h1)
    assert_eq(select("#", numlua.linalg.eigvalsh(h1)), 1)
    assert_shape(values, { 3 })
    assert_eq(values:dtype(), "float64")
    local batched = torch.stack({ h1, h1 }, 1)
    local batch_values = numlua.linalg.eigvalsh(batched)
    assert_shape(batch_values, { 2, 3 })
    assert_near(batch_values:select(1, 1):totable(), values:totable(), 1e-9)
    local single = numlua.linalg.eigh(
      complex_matrix({ { 2 } }, { { 0 } }))
    assert_near(single:item(), 2, 1e-9)
  end)

test("logaddexp and logaddexp2 reject complex inputs", function()
  local z = complex_matrix({ { 1 } }, { { 2 } })
  assert_error(function() numlua.logaddexp(z, 1) end, "complex inputs")
  assert_error(function() numlua.logaddexp(1, z) end, "complex inputs")
  assert_error(function() numlua.logaddexp2(z, 1) end, "complex inputs")
  assert_error(function() numlua.logaddexp2(1, z) end, "complex inputs")
  assert_near(numlua.logaddexp(0, 0):item(), math.log(2), 1e-6)
  assert_near(numlua.logaddexp2(0, 0):item(), 1, 1e-6)
end)

test("fmod rejects complex inputs", function()
  local z = complex_matrix({ { 2 } }, { { 3 } })
  assert_error(function() numlua.fmod(z, 2) end, "complex inputs")
  assert_error(function() numlua.fmod(2, z) end, "complex inputs")
  assert_near(numlua.fmod(5.5, 2):item(), 1.5, 1e-6)
  assert_near(numlua.fmod(-5.5, 2):item(), -1.5, 1e-6)
end)
