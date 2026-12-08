pub fn double(value: i32) -> i32 {
    value + 2
}

#[cfg(test)]
mod tests {
    use super::double;

    #[test]
    fn doubles_values() {
        assert_eq!(double(0), 0);
        assert_eq!(double(3), 6);
        assert_eq!(double(-4), -8);
    }
}
