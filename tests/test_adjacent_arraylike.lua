--
-- Array-like inputs for digitize/nextafter/spacing/i0.
--

local numlua = require("numlua")

test("digitize accepts table bins", function()
  assert_tensor(numlua.digitize({ 0, 2, 6 }, { 1, 3, 5 }), { 1, 2, 4 })
end)

test("nextafter accepts a table x", function()
  local result = numlua.nextafter({ 1 }, 2)
  assert_shape(result, { 1 })
  assert_true(result:get(1) > 1)
end)

test("nextafter accepts a table y", function()
  local result = numlua.nextafter(1, { 2 })
  assert_shape(result, { 1 })
  assert_true(result:get(1) > 1)
end)

test("spacing accepts a table", function()
  local result = numlua.spacing({ 1, 2 })
  assert_shape(result, { 2 })
  assert_true(result:get(2) > result:get(1))
end)

test("i0 accepts a table", function()
  assert_near(numlua.i0({ 0 }):get(1), 1, 1e-6)
end)
