--
-- Strict/table squeeze and table unsqueeze axes.
--

local numlua = require("numlua")

test("squeeze validates non-unit axes", function()
  assert_error(function() numlua.squeeze(numlua.zeros(2, 1), 1) end,
    "size not equal to one")
  assert_error(function() numlua.squeeze(numlua.zeros(2, 1), 0) end,
    "non-zero integer")
end)

test("squeeze accepts multiple axes in a table", function()
  local t = numlua.zeros(1, 3, 1)
  assert_shape(numlua.squeeze(t, { 1, 3 }), { 3 })
  assert_shape(numlua.squeeze(t, { -1, 1 }), { 3 })
end)

test("squeeze rejects duplicate axes", function()
  assert_error(function() numlua.squeeze(numlua.zeros(1, 3, 1), { 1, -3 }) end,
    "duplicate axis")
end)

test("unsqueeze accepts multiple axes in a table", function()
  assert_shape(numlua.unsqueeze({ 1, 2 }, { 1, 3 }), { 1, 2, 1 })
  assert_shape(numlua.unsqueeze({ 1, 2 }, { -1, 1 }), { 1, 2, 1 })
end)

test("unsqueeze validates duplicates and ranges", function()
  assert_error(function() numlua.unsqueeze({ 1, 2 }, { 1, 1 }) end,
    "unique and in range")
  assert_error(function() numlua.unsqueeze({ 1, 2 }, 4) end,
    "unique and in range")
end)
