--
-- Real-only real/imag/conj and fmod/fix helpers.
--

local numlua = require("numlua")

test("fmod accepts tables", function()
  assert_near(numlua.fmod({ 5.5, -5.5 }, { 2, 2 }):totable(),
    { 1.5, -1.5 }, 1e-6)
end)

test("fix accepts a table", function()
  assert_tensor(numlua.fix({ -1.9, 2.9 }), { -1, 2 })
end)

test("real accepts a table", function()
  assert_tensor(numlua.real({ 1, 2 }), { 1, 2 })
end)

test("imag accepts a table", function()
  local result = numlua.imag({ 1, 2 })
  assert_tensor(result, { 0, 0 })
  assert_dtype(result, numlua.dtype({ 1, 2 }))
end)

test("conj accepts a table", function()
  assert_tensor(numlua.conj({ 1, 2 }), { 1, 2 })
end)
