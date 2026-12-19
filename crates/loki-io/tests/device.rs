//! Tests for the POD device mirrors (`DeviceIoRequest`, `DeviceIoStatus`,
//! `DeviceIoBatchHeader`).

use std::mem::{align_of, size_of};

use loki_io::{
    AlignedBuffer, DeviceIoBatchHeader, DeviceIoRequest, DeviceIoStatus, IoBatch, IoRequest,
    IoStatus, Operation, DEVICE_FLAG_WRITE, DEVICE_STATUS_IO_ERROR, DEVICE_STATUS_NOT_COMPLETED,
    DEVICE_STATUS_PENDING, DEVICE_STATUS_SUCCESS,
};

#[test]
fn layouts_are_fixed_and_repr_c_sized() {
    assert_eq!(size_of::<DeviceIoRequest>(), 24);
    assert_eq!(align_of::<DeviceIoRequest>(), 8);
    assert_eq!(size_of::<DeviceIoStatus>(), 16);
    assert_eq!(align_of::<DeviceIoStatus>(), 4);
    assert_eq!(size_of::<DeviceIoBatchHeader>(), 16);
    assert_eq!(align_of::<DeviceIoBatchHeader>(), 4);

    // Status codes are distinct and stable.
    assert_eq!(DEVICE_STATUS_PENDING, 0);
    assert_eq!(DEVICE_STATUS_SUCCESS, 1);
    assert_eq!(DEVICE_STATUS_NOT_COMPLETED, 2);
    assert_eq!(DEVICE_STATUS_IO_ERROR, 3);
    assert_eq!(DEVICE_FLAG_WRITE, 1);
}

#[test]
fn request_descriptor_roundtrips_operation_and_key() {
    let read = DeviceIoRequest::new(42, 0x1000_2000, 7, Operation::Read);
    assert_eq!(read.block, 42);
    assert_eq!(read.addr, 0x1000_2000);
    assert_eq!(read.key, 7);
    assert_eq!(read.flags, 0);
    assert!(!read.is_write());
    assert_eq!(read.operation(), Operation::Read);

    let write = DeviceIoRequest::new(43, 0x3000_4000, 8, Operation::Write);
    assert_eq!(write.flags, DEVICE_FLAG_WRITE);
    assert!(write.is_write());
    assert_eq!(write.operation(), Operation::Write);

    // Unknown flag bits do not change the decoded operation.
    let mut flagged = read;
    flagged.flags = 0x8000_0000;
    assert_eq!(flagged.operation(), Operation::Read);
    assert!(!flagged.is_write());

    let host = IoRequest::new(99, AlignedBuffer::new_blocks(1));
    let converted = DeviceIoRequest::from_request(&host, 0xDEAD_BEEF, 123, Operation::Write);
    assert_eq!(converted.block, 99);
    assert_eq!(converted.addr, 0xDEAD_BEEF);
    assert_eq!(converted.key, 123);
    assert!(converted.is_write());
    assert_eq!(converted.operation(), Operation::Write);
}

#[test]
fn status_descriptor_encodes_every_host_status() {
    let s = DeviceIoStatus::from_status(&IoStatus::Pending, 10);
    assert_eq!(s.code, DEVICE_STATUS_PENDING);
    assert_eq!(s.os_code, 0);
    assert_eq!(s.key, 10);
    assert_eq!(s.reserved, 0);
    assert_eq!(s.os_code(), None);

    let s = DeviceIoStatus::from_status(&IoStatus::Success, 11);
    assert_eq!(s.code, DEVICE_STATUS_SUCCESS);
    assert_eq!(s.os_code, 0);
    assert_eq!(s.os_code(), None);

    let s = DeviceIoStatus::from_status(&IoStatus::NotCompleted, 12);
    assert_eq!(s.code, DEVICE_STATUS_NOT_COMPLETED);
    assert_eq!(s.key, 12);
    assert_eq!(s.os_code(), None);

    let err = IoStatus::IoError {
        os_code: Some(1117),
        message: "device not ready".to_string(),
    };
    let s = DeviceIoStatus::from_status(&err, 13);
    assert_eq!(s.code, DEVICE_STATUS_IO_ERROR);
    assert_eq!(s.os_code, 1117);
    assert_eq!(s.os_code(), Some(1117));
    assert_eq!(s.key, 13);
    assert_eq!(s.reserved, 0);

    let err_no_code = IoStatus::IoError {
        os_code: None,
        message: "backend panicked".to_string(),
    };
    let s = DeviceIoStatus::from_status(&err_no_code, 14);
    assert_eq!(s.code, DEVICE_STATUS_IO_ERROR);
    assert_eq!(s.os_code, 0);
    assert_eq!(s.os_code(), None);
    assert_eq!(s.key, 14);
}

#[test]
fn batch_header_mirrors_count_capacity_and_operation() {
    let mut batch = IoBatch::new(8);
    batch.set_count(3);
    let header = DeviceIoBatchHeader::from_batch(&batch, Operation::Read);
    assert_eq!(header.count, 3);
    assert_eq!(header.capacity, 8);
    assert_eq!(header.op, 0);
    assert_eq!(header.reserved, 0);
    assert_eq!(header.operation(), Operation::Read);

    batch.set_count(9); // count may exceed capacity; header mirrors it verbatim
    let header = DeviceIoBatchHeader::from_batch(&batch, Operation::Write);
    assert_eq!(header.count, 9);
    assert_eq!(header.capacity, 8);
    assert_eq!(header.op, 1);
    assert_eq!(header.operation(), Operation::Write);

    let mut header = DeviceIoBatchHeader::from_batch(&IoBatch::new(0), Operation::Read);
    header.op = 7; // anything other than 1 decodes as a read
    assert_eq!(header.operation(), Operation::Read);
}
