--
-- asfortranarray/isfortran and busday helpers.
--

local numlua = require("numlua")

test("asfortranarray creates F-contiguous copies", function()
  local source = { { 1, 2, 3 }, { 4, 5, 6 } }
  local f = numlua.asfortranarray(source)
  assert_tensor(f, source)
  assert_eq(numlua.isfortran(f), true)
  local c = numlua.ascontiguousarray(f)
  assert_tensor(c, source)
  assert_eq(numlua.isfortran(c), false)
  assert_eq(numlua.isfortran(numlua.zeros(2, 2)), false)
  assert_eq(numlua.isfortran(1), false)
end)

test("is_busday supports weekends, holidays and weekmask", function()
  assert_eq(numlua.is_busday("2020-01-06"):item(), true)
  assert_eq(numlua.is_busday("2020-01-04"):item(), false)
  assert_eq(numlua.is_busday("2020-01-01",
    "1111100", { "2020-01-01" }):item(), false)
  local weekend = numlua.is_busday({ "2020-01-04", "2020-01-06" },
    "0000011")
  assert_tensor(weekend, { true, false })
end)

test("busday_count counts business days", function()
  assert_eq(numlua.busday_count("2020-01-01", "2020-01-08"):item(), 5)
  assert_eq(numlua.busday_count("2020-01-01", "2020-01-08",
    "1111100", { "2020-01-01" }):item(), 4)
  assert_eq(numlua.busday_count("2020-01-08", "2020-01-01"):item(), -5)
  assert_eq(numlua.busday_count("2020-01-01", "2020-01-01"):item(), 0)
end)

test("busday_offset applies offsets and roll modes", function()
  assert_eq(numlua.busday_offset("2020-01-03", 1), "2020-01-06")
  assert_eq(numlua.busday_offset("2020-01-04", 1, "forward"),
    "2020-01-07")
  assert_error(function()
    numlua.busday_offset("2020-01-04", 1)
  end, "business day")
  local shifted = numlua.busday_offset(
    { "2020-01-03", "2020-01-06" }, { 1, -1 })
  assert_eq(shifted[1], "2020-01-06")
  assert_eq(shifted[2], "2020-01-03")
end)

test("busday validation", function()
  assert_error(function() numlua.is_busday("bad") end, "invalid date")
  assert_error(function() numlua.is_busday("2020-01-01", "abc") end,
    "7-character")
  assert_error(function() numlua.busday_offset("2020-01-01", 1, "bad") end,
    "invalid roll")
end)
